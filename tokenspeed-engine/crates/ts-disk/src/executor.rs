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
    memory::is_range_mapped,
    psync, uring,
};

/// The largest fixed buffer io_uring registers; memory is registered in
/// pieces of at most this size, and no request crosses a piece.
pub(crate) const PIECE_BYTES: usize = 1 << 30;
// Apply io_uring's fixed-buffer limit at startup so both backends accept
// the same piece tables.
const MAX_PIECES: usize = 16_384;

/// How jobs reach the device. Chosen explicitly: io_uring needs a kernel and
/// a seccomp policy that allow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// io_uring with per-piece fixed buffers where supported.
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
/// From submission until the job's completion callback runs or
/// [`Executor::close`] returns `Ok(())` or a drained fault where
/// [`CloseError::is_memory_safe_to_unmap`] is true, the address range must
/// remain valid and CPU-accessible. A read needs writable memory with exclusive
/// access for the executor. A write needs readable memory whose contents stay
/// unchanged and can be shared with other readers.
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

/// How a job ended, and how long it took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobReport {
    /// Whether every range moved.
    pub outcome: Result<(), IoError>,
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
    },
    /// The job was cancelled, or the executor closed, before all of it was
    /// issued. What was issued retired.
    #[error("the disk job was cancelled")]
    Cancelled,
}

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

/// Why [`Executor::close`] did not complete cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CloseError {
    /// This caller's wait deadline expired before shutdown finished.
    /// Another [`Executor::close`] call can still confirm shutdown.
    #[error("timed out waiting for disk executor shutdown")]
    TimedOut,
    /// Called from an executor worker thread, which cannot wait for itself.
    /// Shutdown was initiated; another thread can call [`Executor::close`] to
    /// confirm it.
    #[error("disk executor close called from a worker thread")]
    CalledFromWorker,
    /// Called from an active cancellation callback running on this thread,
    /// which cannot wait for itself to return. Shutdown was initiated; call
    /// [`Executor::close`] again after the callback returns or from another
    /// thread to confirm retirement.
    #[error("disk executor close called from an active cancellation callback")]
    CalledFromCallback,
    /// All workers exited and all kernel I/O retired, so registered memory is
    /// safe to unmap, but a backend error broke down the executor.
    #[error("disk backend broke down; all I/O retired")]
    BackendBreakdown,
    /// All workers exited and all kernel I/O retired, so registered memory is
    /// safe to unmap, but a worker thread panicked.
    #[error("a disk worker panicked; all I/O retired")]
    WorkerPanic,
    /// All workers exited and all kernel I/O retired, so registered memory is
    /// safe to unmap, but a cancellation callback panicked.
    #[error("a disk cancellation callback panicked; all I/O retired")]
    CallbackPanic,
    /// Kernel I/O or fixed-buffer registrations could not be proven retired.
    /// Registered memory must stay mapped for the life of the process.
    #[error("kernel I/O remains unretired; registered memory must stay mapped")]
    Unretired,
    /// The background thread reaper could not start, so worker threads could
    /// not be joined. Registered memory must stay mapped for the life of the
    /// process.
    #[error("disk thread reaper failed to start; registered memory must stay mapped")]
    ReaperFailed,
}

impl CloseError {
    /// Whether calling [`Executor::close`] again (from outside worker threads
    /// and active callbacks) may still observe completed shutdown.
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::TimedOut | Self::CalledFromWorker | Self::CalledFromCallback
        )
    }

    /// Whether all workers exited and all kernel I/O retired, making it safe
    /// for the caller to unmap registered memory.
    pub fn is_memory_safe_to_unmap(self) -> bool {
        matches!(
            self,
            Self::BackendBreakdown | Self::WorkerPanic | Self::CallbackPanic
        )
    }
}

/// Default budget for draining kernel I/O during shutdown.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The registered memory, cut into fixed-buffer pieces, by address.
#[derive(Debug, Clone)]
pub(crate) struct Pieces {
    /// (start, end) of each piece, sorted and disjoint.
    pieces: Vec<(usize, usize)>,
}

impl Pieces {
    pub(crate) fn new(memory: &[(usize, usize)]) -> Result<Self, StartError> {
        if memory.is_empty() {
            return Err(StartError::Memory("at least one region is required"));
        }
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
                if pieces.len() == MAX_PIECES {
                    return Err(StartError::Memory("too many fixed-buffer pieces"));
                }
                let piece_end = start + (end - start).min(PIECE_BYTES);
                pieces.push((start, piece_end));
                start = piece_end;
            }
        }
        Ok(Self { pieces })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pieces.iter().copied()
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
    pub(crate) fn split(
        &self,
        io: Io,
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
                direction,
                file_offset,
                address,
                len,
                piece: u16::try_from(index).expect("pieces fit u16"),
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
    active_callbacks: usize,
    callback_threads: Vec<thread::ThreadId>,
    leases: Vec<Box<dyn std::any::Any + Send + Sync>>,
    executor_dropped: bool,
    failure: Option<CloseError>,
    #[cfg(test)]
    reaper_spawn_error: Option<io::Error>,
    #[cfg(test)]
    drop_timeout: Option<Duration>,
}

#[cfg(test)]
thread_local! {
    static FAIL_SPAWN_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

#[derive(Default, PartialEq, Eq)]
enum Shutdown {
    #[default]
    Open,
    Closing,
    Closed,
    ReaperFailed,
}

impl Executor {
    /// Start running jobs between `file` and `memory`, a list of `(address,
    /// size)` regions. Keep the registered regions valid and mapped until
    /// [`Executor::close`] returns `Ok(())` or a drained fault where
    /// [`CloseError::is_memory_safe_to_unmap`] is true. After a timeout, close
    /// can be called again to confirm shutdown. An unretired or reaper failure
    /// requires the regions to stay mapped for the life of the process. Until a
    /// job's completion callback runs or shutdown confirms retirement,
    /// each submitted [`Io`] needs matching CPU permissions and access:
    /// writable and exclusive for reads from disk, readable and unchanged
    /// for writes to disk.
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
        if pieces
            .iter()
            .any(|(start, end)| !is_range_mapped(start, end - start))
        {
            return Err(StartError::Memory("region is not mapped"));
        }
        let file = Arc::new(file);
        let limits = Limits {
            depth: config.queue_depth,
            write_depth: config.write_queue_depth,
        };
        let eventfd = match config.backend {
            Backend::IoUring => Some(new_eventfd().map_err(StartError::Ring)?),
            Backend::Psync => None,
        };
        let executor = Self::new(
            Arc::new(Shared::new(limits, eventfd)),
            pieces,
            file.size(),
            config.max_io_bytes,
        );
        // Spawn the pacer first so thread exhaustion fails before registering
        // fixed buffers. On any failure below, zero jobs have been submitted,
        // so join already-spawned threads directly instead of spawning a reaper.
        let started = (|| -> Result<(), StartError> {
            let rate = config.write_bytes_per_second;
            let max_io_bytes = config.max_io_bytes;
            executor.spawn("ts-disk-pacer".to_owned(), move |shared| {
                dispatch::pace(shared, rate, max_io_bytes);
            })?;
            match config.backend {
                Backend::IoUring => {
                    let ring = uring::Ring::new(
                        &file,
                        &executor.pieces,
                        config.queue_depth,
                        config.max_io_bytes,
                    )
                    .map_err(StartError::Ring)?;
                    let was_r_disabled = ring.is_r_disabled();
                    if let Err(enable_error) = executor.spawn_ring_and_wait(file.clone(), ring)? {
                        executor.join_last_worker();
                        if was_r_disabled && uring::is_enable_fallback(&enable_error) {
                            let fallback = uring::Ring::new_enabled(
                                &file,
                                &executor.pieces,
                                config.queue_depth,
                                config.max_io_bytes,
                            )
                            .map_err(StartError::Ring)?;
                            if let Err(fallback_error) =
                                executor.spawn_ring_and_wait(file, fallback)?
                            {
                                executor.join_last_worker();
                                return Err(StartError::Ring(fallback_error));
                            }
                        } else {
                            return Err(StartError::Ring(enable_error));
                        }
                    }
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
            Ok(())
        })();
        if let Err(error) = started {
            executor.abort_start();
            return Err(error);
        }
        Ok(executor)
    }

    fn abort_start(&self) {
        let threads = {
            let mut state = self.lifecycle.state.lock();
            let _ = self.shared.queues.lock().close();
            state.shutdown = Shutdown::Closing;
            state.worker_ids.clear();
            std::mem::take(&mut state.threads)
        };
        self.shared.wake();
        for worker in threads {
            let worker_name = worker.thread().name().unwrap_or("<unnamed>").to_owned();
            if let Err(payload) = worker.join() {
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        worker = worker_name.as_str(),
                        panic = dispatch::panic_message(payload.as_ref()),
                        "disk worker thread panicked during start rollback"
                    );
                });
                dispatch::forget_opaque_panic(payload);
            }
        }
        let mut state = self.lifecycle.state.lock();
        state.shutdown = Shutdown::Closed;
        self.lifecycle.changed.notify_all();
    }

    /// Attach an ownership lease (for example an `Arc<Memory>` or a Python
    /// reference owning the Host cache pool) for registered memory accessed by
    /// this executor. Attached leases are dropped only once [`Executor::close`]
    /// confirms all workers exited and all kernel I/O retired (`Ok(())` or a
    /// fault with [`CloseError::is_memory_safe_to_unmap`]); if shutdown cannot
    /// prove retirement, the leases are retained for the life of the process.
    pub fn retain_until_retired(&self, lease: impl std::any::Any + Send + Sync + 'static) {
        let mut state = self.lifecycle.state.lock();
        if is_safe_retired(&state) {
            drop(state);
            drop_lease_contained(Box::new(lease));
            return;
        }
        if state.shutdown == Shutdown::ReaperFailed || state.failure == Some(CloseError::Unretired)
        {
            drop(state);
            std::mem::forget(lease);
            return;
        }
        state.leases.push(Box::new(lease));
    }

    pub(super) fn new(
        shared: Arc<Shared>,
        pieces: Pieces,
        file_size: u64,
        max_io_bytes: usize,
    ) -> Self {
        Self {
            shared,
            pieces,
            file_size,
            max_io_bytes,
            lifecycle: Arc::new(Lifecycle::default()),
        }
    }

    fn spawn_ring_and_wait(
        &self,
        file: Arc<DiskFile>,
        ring: uring::Ring,
    ) -> Result<io::Result<()>, StartError> {
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        // Keep `file` alive until after `spawn` returns so a rejected closure
        // drops `ring` before the last `DiskFile` handle on startup rollback.
        let _file_guard = file.clone();
        self.spawn("ts-disk-uring".to_owned(), move |shared| {
            let _file = RingFile {
                file: Some(file),
                shared,
            };
            ring.run_with_ready(shared, Some(ready_tx));
        })?;
        match ready_rx.recv() {
            Ok(result) => Ok(result),
            Err(_) => Ok(Err(io::Error::other(
                "io_uring worker exited before activation",
            ))),
        }
    }

    fn join_last_worker(&self) {
        let worker = {
            let mut state = self.lifecycle.state.lock();
            state.worker_ids.pop();
            state.threads.pop()
        };
        if let Some(worker) = worker {
            let worker_name = worker.thread().name().unwrap_or("<unnamed>").to_owned();
            if let Err(payload) = worker.join() {
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        worker = worker_name.as_str(),
                        panic = dispatch::panic_message(payload.as_ref()),
                        "disk io_uring worker panicked during startup activation"
                    );
                });
                dispatch::forget_opaque_panic(payload);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn spawn_ring(
        &self,
        file: Arc<DiskFile>,
        ring: uring::Ring,
    ) -> Result<(), StartError> {
        // Keep `file` alive until after `spawn` returns so a rejected closure
        // drops `ring` before the last `DiskFile` handle on startup rollback.
        let _file_guard = file.clone();
        self.spawn("ts-disk-uring".to_owned(), move |shared| {
            let _file = RingFile {
                file: Some(file),
                shared,
            };
            ring.run(shared);
        })
    }

    pub(crate) fn spawn(
        &self,
        name: String,
        run: impl FnOnce(&Arc<Shared>) + Send + 'static,
    ) -> Result<(), StartError> {
        #[cfg(test)]
        if FAIL_SPAWN_NAME.with(|target| target.borrow().as_deref() == Some(name.as_str())) {
            return Err(StartError::Thread(io::Error::from_raw_os_error(
                libc::EAGAIN,
            )));
        }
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

    /// Queue `job`; `done` runs once with its report, after every request
    /// it issued retired. It can run on an executor thread or in a call to
    /// [`Self::cancel`] or [`Self::close`], so it must be quick.
    pub fn submit(
        &self,
        job: Job,
        done: impl FnOnce(JobReport) + Send + 'static,
    ) -> Result<JobId, SubmitError> {
        if job.ios.is_empty() {
            return Err(SubmitError::Empty);
        }
        let mut chunks = Vec::with_capacity(job.ios.len());
        for &io in &job.ios {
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
                .split(io, job.direction, self.max_io_bytes)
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
    /// retired. A job that already reported is ignored. If cancellation retires
    /// `job` synchronously and its callback panics, [`CloseError::CallbackPanic`]
    /// is recorded for later [`Self::close`] calls before the panic propagates.
    pub fn cancel(&self, job: JobId) {
        let current = thread::current().id();
        // Declare the guard before `finished` so `finished` always drops before
        // `active_callbacks` decrements, even if `wake` or the callback unwinds.
        let mut _guard = None;
        let finished = {
            let mut state = self.lifecycle.state.lock();
            let finished = self.shared.queues.lock().cancel(job.0);
            if finished.is_some() {
                state.active_callbacks += 1;
                state.callback_threads.push(current);
                _guard = Some(CallbackGuard {
                    lifecycle: &self.lifecycle,
                    thread: current,
                });
            }
            finished
        };
        self.shared.wake();
        if let Some(item) = finished {
            let record_panic = || {
                let mut state = self.lifecycle.state.lock();
                state.failure.get_or_insert(CloseError::CallbackPanic);
                self.lifecycle.changed.notify_all();
            };
            dispatch::report_with_on_panic(vec![item], record_panic);
        }
    }

    /// The queues now.
    pub fn pressure(&self) -> Pressure {
        self.shared.queues.lock().pressure(Instant::now())
    }

    /// What the executor did so far.
    pub fn stats(&self) -> Stats {
        self.shared.queues.lock().stats()
    }

    /// Whether the backend broke down and stopped admitting work.
    pub fn broken(&self) -> bool {
        self.shared.queues.lock().broken()
    }

    /// Cancel queued work and wait for the threads and active cancellation
    /// callbacks to stop. The first closer runs callbacks for jobs it cancels
    /// synchronously; `timeout` starts on entry and bounds any remaining wait
    /// after those callbacks finish. A close called from an executor worker
    /// returns [`CloseError::CalledFromWorker`], and a close called from an
    /// active cancellation callback returns [`CloseError::CalledFromCallback`],
    /// unless a permanent unsafe failure ([`CloseError::ReaperFailed`] or
    /// [`CloseError::Unretired`]) is already known. A caller whose deadline
    /// expires before shutdown completes receives [`CloseError::TimedOut`] and
    /// can call close again. Once all workers exit, all active cancellation
    /// callbacks finish, and all kernel I/O retires, any recorded breakdown or
    /// panic returns a drained fault ([`CloseError::is_memory_safe_to_unmap`]
    /// is true) and attached leases are released. Unretired kernel I/O or
    /// reaper start failure returns [`CloseError::Unretired`] or
    /// [`CloseError::ReaperFailed`], keeping attached leases alive and
    /// requiring registered memory to stay mapped.
    pub fn close(&self, timeout: Duration) -> Result<(), CloseError> {
        let start = Instant::now();
        let current = thread::current().id();
        let mut state = self.lifecycle.state.lock();
        if state.shutdown == Shutdown::Open {
            {
                // Declare `_guard` before `finished` so callbacks drop before
                // `active_callbacks` reaches zero, even on unwind.
                let mut _guard = None;
                let (finished, reaper_error) = {
                    let finished = self.shared.queues.lock().close();
                    state.shutdown = Shutdown::Closing;
                    if !finished.is_empty() {
                        state.active_callbacks += 1;
                        state.callback_threads.push(current);
                        _guard = Some(CallbackGuard {
                            lifecycle: &self.lifecycle,
                            thread: current,
                        });
                    }
                    let reaper_error = self.start_reaper(&mut state);
                    (finished, reaper_error)
                };
                drop(state);
                self.shared.wake();
                if let Some(error) = reaper_error {
                    dispatch::log_error_contained(|| {
                        tracing::error!(%error, "starting the disk thread reaper failed");
                    });
                }
                if !finished.is_empty() {
                    let record_panic = || {
                        let mut state = self.lifecycle.state.lock();
                        state.failure.get_or_insert(CloseError::CallbackPanic);
                        self.lifecycle.changed.notify_all();
                    };
                    if let Some(payload) =
                        dispatch::report_catching_with_on_panic(finished, record_panic)
                    {
                        dispatch::log_error_contained(|| {
                            tracing::error!(
                                panic = dispatch::panic_message(payload.as_ref()),
                                "disk cancellation callback panicked during close"
                            );
                        });
                        dispatch::forget_opaque_panic(payload);
                    }
                }
            }
            state = self.lifecycle.state.lock();
        }
        if state.shutdown == Shutdown::ReaperFailed {
            return Err(state.failure.unwrap_or(CloseError::ReaperFailed));
        }
        if state.worker_ids.contains(&current) {
            return Err(if state.failure == Some(CloseError::Unretired) {
                CloseError::Unretired
            } else {
                CloseError::CalledFromWorker
            });
        }
        if state.callback_threads.contains(&current) {
            return Err(if state.failure == Some(CloseError::Unretired) {
                CloseError::Unretired
            } else {
                CloseError::CalledFromCallback
            });
        }
        loop {
            if state.shutdown == Shutdown::ReaperFailed {
                return Err(state.failure.unwrap_or(CloseError::ReaperFailed));
            }
            if state.shutdown == Shutdown::Closed && state.active_callbacks == 0 {
                let result = state.failure.map_or(Ok(()), Err);
                let leases = take_leases_if_safe_retired(&mut state);
                drop(state);
                drop_leases_contained(leases);
                return result;
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(CloseError::TimedOut);
            }
            self.lifecycle.changed.wait_for(&mut state, remaining);
        }
    }

    fn start_reaper(&self, state: &mut LifecycleState) -> Option<io::Error> {
        if state.threads.is_empty() {
            let queues = self.shared.queues.lock();
            let abandoned = queues.has_inflight();
            let broken = queues.broken();
            drop(queues);
            if abandoned || self.shared.unretired() {
                self.shared.mark_unretired();
                state.failure = Some(CloseError::Unretired);
                std::mem::forget(std::mem::take(&mut state.leases));
            } else if broken {
                state.failure.get_or_insert(CloseError::BackendBreakdown);
            }
            state.shutdown = Shutdown::Closed;
            self.lifecycle.changed.notify_all();
            return None;
        }
        let lifecycle = self.lifecycle.clone();
        let shared = self.shared.clone();
        // The reaper joins workers through thread-local teardown so the
        // closing thread can enforce its timeout. It takes ownership of the
        // handles only after startup succeeds, never runs arbitrary panic
        // payload destructors on its thread, and publishes terminal shutdown
        // before emitting diagnostics so a reentrant tracing subscriber calling
        // `close` cannot stall on the reaper itself.
        let spawn = || {
            thread::Builder::new()
                .name("ts-disk-reaper".to_owned())
                .spawn(move || {
                    let mut guard = ReaperGuard {
                        lifecycle: &lifecycle,
                        shared: &shared,
                        published: false,
                    };
                    let threads = std::mem::take(&mut lifecycle.state.lock().threads);
                    let mut worker_panics = Vec::new();
                    for worker in threads {
                        let worker_name = worker.thread().name().unwrap_or("<unnamed>").to_owned();
                        if let Err(payload) = worker.join() {
                            let panic_msg = dispatch::panic_message(payload.as_ref()).to_owned();
                            dispatch::forget_opaque_panic(payload);
                            worker_panics.push((worker_name, panic_msg));
                            lifecycle
                                .state
                                .lock()
                                .failure
                                .get_or_insert(CloseError::WorkerPanic);
                            lifecycle.changed.notify_all();
                        }
                    }
                    let queues = shared.queues.lock();
                    let abandoned = queues.has_inflight();
                    let broken = queues.broken();
                    drop(queues);
                    let leases = {
                        let mut state = lifecycle.state.lock();
                        if abandoned || shared.unretired() {
                            shared.mark_unretired();
                            state.failure = Some(CloseError::Unretired);
                            std::mem::forget(std::mem::take(&mut state.leases));
                        } else if broken {
                            state.failure.get_or_insert(CloseError::BackendBreakdown);
                        }
                        state.worker_ids.clear();
                        state.shutdown = Shutdown::Closed;
                        guard.published = true;
                        lifecycle.changed.notify_all();
                        if state.executor_dropped {
                            take_leases_if_safe_retired(&mut state)
                        } else {
                            Vec::new()
                        }
                    };
                    drop_leases_contained(leases);
                    for (worker_name, panic_msg) in worker_panics {
                        dispatch::log_error_contained(|| {
                            tracing::error!(
                                worker = worker_name.as_str(),
                                panic = panic_msg.as_str(),
                                "disk worker thread panicked"
                            );
                        });
                    }
                })
        };
        #[cfg(test)]
        let result = state.reaper_spawn_error.take().map_or_else(spawn, Err);
        #[cfg(not(test))]
        let result = spawn();
        if let Err(error) = result {
            if state.failure != Some(CloseError::Unretired) {
                state.failure = Some(CloseError::ReaperFailed);
            }
            std::mem::forget(std::mem::take(&mut state.leases));
            state.shutdown = Shutdown::ReaperFailed;
            self.lifecycle.changed.notify_all();
            return Some(error);
        }
        None
    }

    #[cfg(test)]
    pub(super) fn close_failure(&self) -> Option<CloseError> {
        self.lifecycle.state.lock().failure
    }
}

fn is_safe_retired(state: &LifecycleState) -> bool {
    state.shutdown == Shutdown::Closed
        && state.active_callbacks == 0
        && state
            .failure
            .is_none_or(CloseError::is_memory_safe_to_unmap)
}

fn take_leases_if_safe_retired(
    state: &mut LifecycleState,
) -> Vec<Box<dyn std::any::Any + Send + Sync>> {
    if is_safe_retired(state) {
        std::mem::take(&mut state.leases)
    } else {
        Vec::new()
    }
}

fn drop_lease_contained(lease: Box<dyn std::any::Any + Send + Sync>) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        drop(lease);
    })) {
        dispatch::log_error_contained(|| {
            tracing::error!(
                panic = dispatch::panic_message(payload.as_ref()),
                "retained disk memory lease destructor panicked during shutdown"
            );
        });
        dispatch::forget_opaque_panic(payload);
    }
}

fn drop_leases_contained(leases: Vec<Box<dyn std::any::Any + Send + Sync>>) {
    for lease in leases {
        drop_lease_contained(lease);
    }
}

struct RingFile<'a> {
    file: Option<Arc<DiskFile>>,
    shared: &'a Shared,
}

impl Drop for RingFile<'_> {
    fn drop(&mut self) {
        if self.shared.unretired() {
            // The retained ring still refers to this file descriptor.
            std::mem::forget(self.file.take());
        }
    }
}

struct CallbackGuard<'a> {
    lifecycle: &'a Lifecycle,
    thread: thread::ThreadId,
}

impl Drop for CallbackGuard<'_> {
    fn drop(&mut self) {
        let leases = {
            let mut state = self.lifecycle.state.lock();
            state.active_callbacks -= 1;
            if let Some(pos) = state
                .callback_threads
                .iter()
                .position(|&id| id == self.thread)
            {
                state.callback_threads.swap_remove(pos);
            }
            self.lifecycle.changed.notify_all();
            if state.executor_dropped {
                take_leases_if_safe_retired(&mut state)
            } else {
                Vec::new()
            }
        };
        drop_leases_contained(leases);
    }
}

struct ReaperGuard<'a> {
    lifecycle: &'a Lifecycle,
    shared: &'a Shared,
    published: bool,
}

impl Drop for ReaperGuard<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.shared.mark_unretired();
            let mut state = self.lifecycle.state.lock();
            state.failure = Some(CloseError::Unretired);
            std::mem::forget(std::mem::take(&mut state.leases));
            state.worker_ids.clear();
            state.shutdown = Shutdown::Closed;
            self.lifecycle.changed.notify_all();
        }
    }
}

/// Publishes unretired I/O or a panic when a worker exits.
struct ExitNotice<'a> {
    lifecycle: &'a Lifecycle,
    shared: &'a Shared,
}

impl Drop for ExitNotice<'_> {
    fn drop(&mut self) {
        let panicking = thread::panicking();
        if panicking {
            let finished = self.shared.break_down([], []);
            if let Some(extra) = dispatch::report_catching(finished) {
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        panic = dispatch::panic_message(extra.as_ref()),
                        "disk cancellation callback panicked during worker exit"
                    );
                });
                dispatch::forget_opaque_panic(extra);
            }
        }
        let unretired = self.shared.unretired();
        if unretired || panicking {
            let mut state = self.lifecycle.state.lock();
            if unretired {
                state.failure = Some(CloseError::Unretired);
            } else {
                state.failure.get_or_insert(CloseError::WorkerPanic);
            }
            self.lifecycle.changed.notify_all();
        }
    }
}

impl Drop for Executor {
    /// Attempt bounded shutdown. Failure leaves any unretired resources
    /// retained and requires the registered memory to stay mapped unless the
    /// error confirms all workers exited and all I/O retired.
    fn drop(&mut self) {
        #[cfg(test)]
        let timeout = self
            .lifecycle
            .state
            .lock()
            .drop_timeout
            .unwrap_or(CLOSE_TIMEOUT);
        #[cfg(not(test))]
        let timeout = CLOSE_TIMEOUT;
        match self.close(timeout) {
            Ok(()) => {}
            Err(error) if error.is_memory_safe_to_unmap() => {
                dispatch::log_error_contained(|| {
                    tracing::warn!(%error, "disk executor closed after a drained fault");
                });
            }
            Err(error) if error.is_retryable() => {
                // Shutdown is still in progress on the reaper (or active
                // callbacks are still unwinding on this thread). Keep attached
                // leases in shared lifecycle state so the reaper or final
                // CallbackGuard releases them if shutdown retires cleanly, or
                // retains them permanently if shutdown establishes Unretired.
                let leases = {
                    let mut state = self.lifecycle.state.lock();
                    state.executor_dropped = true;
                    if state.shutdown == Shutdown::ReaperFailed {
                        std::mem::forget(std::mem::take(&mut state.leases));
                        std::mem::forget(std::mem::take(&mut state.threads));
                        Vec::new()
                    } else if state.failure == Some(CloseError::Unretired) {
                        std::mem::forget(std::mem::take(&mut state.leases));
                        Vec::new()
                    } else {
                        take_leases_if_safe_retired(&mut state)
                    }
                };
                drop_leases_contained(leases);
                dispatch::log_error_contained(|| {
                    tracing::warn!(
                        %error,
                        "disk executor dropped before shutdown confirmed retirement; \
                         retaining attached memory leases until retirement completes"
                    );
                });
            }
            Err(error) => {
                // Permanent unsafe failure (Unretired or ReaperFailed): retain
                // attached memory leases for the life of the process. On
                // ReaperFailed, also forget unjoined worker JoinHandles so
                // dropping LifecycleState never runs an opaque worker panic
                // payload's Drop on the dropping thread.
                {
                    let mut state = self.lifecycle.state.lock();
                    state.executor_dropped = true;
                    std::mem::forget(std::mem::take(&mut state.leases));
                    if state.shutdown == Shutdown::ReaperFailed {
                        std::mem::forget(std::mem::take(&mut state.threads));
                    }
                }
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        %error,
                        "disk executor shutdown did not confirm it is safe to unmap memory"
                    );
                });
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
    use super::*;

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
            .split(io, Direction::Read, 16 * ALIGNMENT)
            .expect("registered");
        let cut: Vec<_> = chunks
            .iter()
            .map(|chunk| (chunk.piece, chunk.file_offset, chunk.len))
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
        assert!(pieces.split(outside, Direction::Read, ALIGNMENT).is_none());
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
            .split(io, Direction::Write, 2 * ALIGNMENT)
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

    #[test]
    fn an_empty_or_oversized_piece_table_is_refused() {
        assert!(Pieces::new(&[]).is_err());
        let regions: Vec<_> = (1..=MAX_PIECES + 1)
            .map(|piece| (piece * ALIGNMENT, ALIGNMENT))
            .collect();
        assert!(Pieces::new(&regions).is_err());
        assert_eq!(
            Pieces::new(&regions[..MAX_PIECES]).unwrap().iter().count(),
            MAX_PIECES
        );
    }

    use std::{
        cell::RefCell,
        panic::{self, AssertUnwindSafe},
        sync::mpsc,
    };

    fn executor_with_worker(
        run: impl FnOnce(&Shared) + Send + 'static,
    ) -> (Executor, mpsc::Receiver<()>) {
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let (done_tx, done) = mpsc::channel();
        let executor = Executor::new(
            shared,
            Pieces::new(&[(ALIGNMENT, ALIGNMENT)]).unwrap(),
            ALIGNMENT as u64,
            ALIGNMENT,
        );
        executor
            .spawn("test-disk-worker".to_owned(), move |shared| {
                run(shared);
                let _ = done_tx.send(());
            })
            .unwrap();
        (executor, done)
    }

    #[test]
    fn worker_panic_is_reported_before_close() {
        let (executor, _) = executor_with_worker(|_| panic!("worker panic"));
        let lifecycle = &executor.lifecycle;
        let mut state = lifecycle.state.lock();
        let wait = lifecycle.changed.wait_while_for(
            &mut state,
            |state| state.failure.is_none(),
            Duration::from_secs(10),
        );
        assert!(!wait.timed_out());
        assert_eq!(state.failure, Some(CloseError::WorkerPanic));
    }

    #[test]
    fn close_reports_unretired_io_after_the_worker_breaks_down_and_exits() {
        let (start_tx, start) = mpsc::channel();
        let (executor, done) = executor_with_worker(move |shared| {
            start.recv().unwrap();
            assert!(shared.queues.lock().next(shared.limits).is_some());
            dispatch::report(shared.break_down([], []));
        });
        let (report_tx, report) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                move |outcome| report_tx.send(outcome).unwrap(),
            )
            .unwrap();
        start_tx.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(executor.broken());
        assert!(matches!(report.try_recv(), Err(mpsc::TryRecvError::Empty)));
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_retryable());
        assert!(!err.is_memory_safe_to_unmap());
        assert!(executor.shared.unretired());
        assert_eq!(executor.close_failure(), Some(CloseError::Unretired));
        for _ in 0..2 {
            assert_eq!(executor.close(Duration::ZERO), Err(CloseError::Unretired));
        }
    }

    #[test]
    fn close_timeout_is_local_to_the_caller() {
        let (release_tx, release) = mpsc::channel();
        let (executor, done) = executor_with_worker(move |_| release.recv().unwrap());
        let first_close = executor.close(Duration::ZERO);
        let second_close = executor.close(Duration::ZERO);
        release_tx.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(first_close, Err(CloseError::TimedOut));
        assert_eq!(second_close, Err(CloseError::TimedOut));
        assert!(CloseError::TimedOut.is_retryable());
        assert!(!CloseError::TimedOut.is_memory_safe_to_unmap());
        assert_eq!(executor.close(Duration::from_secs(5)), Ok(()));
        assert_eq!(executor.close(Duration::ZERO), Ok(()));
    }

    fn write_job() -> Job {
        Job {
            direction: Direction::Write,
            ios: vec![Io {
                file_offset: 0,
                address: ALIGNMENT,
                len: ALIGNMENT,
            }],
        }
    }

    fn queue_write(executor: &Executor, done: impl FnOnce(JobReport) + Send + 'static) {
        executor.submit(write_job(), done).unwrap();
    }

    #[test]
    fn worker_completion_can_close_without_waiting_for_itself() {
        let timeout = Duration::from_secs(5);
        for already_closing in [false, true] {
            let (start_tx, start) = mpsc::channel();
            let (ready_tx, ready) = mpsc::channel();
            let (report_tx, report) = mpsc::channel();
            let (executor, exited) = executor_with_worker(move |shared| {
                start.recv_timeout(timeout).unwrap();
                let finished = {
                    let mut queues = shared.queues.lock();
                    queues.release_write();
                    let chunk = queues.next(shared.limits).unwrap();
                    queues.finish(chunk, Ok(())).unwrap()
                };
                ready_tx.send(()).unwrap();
                report.recv_timeout(timeout).unwrap();
                dispatch::report(vec![finished]);
            });
            let executor = Arc::new(executor);
            let callback_executor = executor.clone();
            let (inner_tx, inner) = mpsc::channel();
            queue_write(&executor, move |report| {
                assert_eq!(report.outcome, Ok(()));
                let started = Instant::now();
                let result = callback_executor.close(timeout);
                inner_tx.send((result, started.elapsed())).unwrap();
            });
            start_tx.send(()).unwrap();
            ready.recv_timeout(timeout).unwrap();

            let (cancelled_tx, cancelled) = mpsc::channel();
            queue_write(&executor, move |report| {
                cancelled_tx.send(report.outcome).unwrap();
            });
            let closer = already_closing.then(|| {
                let executor = executor.clone();
                thread::spawn(move || executor.close(timeout))
            });
            if already_closing {
                assert_eq!(
                    cancelled.recv_timeout(timeout).unwrap(),
                    Err(IoError::Cancelled)
                );
            }

            report_tx.send(()).unwrap();
            let (result, elapsed) = inner.recv_timeout(timeout + timeout).unwrap();
            assert_eq!(result, Err(CloseError::CalledFromWorker));
            assert!(CloseError::CalledFromWorker.is_retryable());
            assert!(!CloseError::CalledFromWorker.is_memory_safe_to_unmap());
            assert!(elapsed < timeout / 2, "{elapsed:?}");
            if !already_closing {
                assert_eq!(
                    cancelled.recv_timeout(timeout).unwrap(),
                    Err(IoError::Cancelled)
                );
            }
            assert_eq!(
                executor.submit(write_job(), |_| {}),
                Err(SubmitError::Closed)
            );
            exited.recv_timeout(timeout).unwrap();
            if let Some(closer) = closer {
                assert_eq!(closer.join().unwrap(), Ok(()));
            }
            assert_eq!(executor.close(timeout), Ok(()));
        }
    }

    struct PanicOnDrop(mpsc::Sender<()>);

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(());
            panic!("cancellation panic payload panicked in Drop");
        }
    }

    #[test]
    fn close_contains_cancellation_panics_and_still_waits_for_workers() {
        let timeout = Duration::from_secs(10);
        let (release_tx, release) = mpsc::channel();
        let (executor, exited) =
            executor_with_worker(move |_| release.recv_timeout(timeout).unwrap());
        let executor = Arc::new(executor);
        let (dropped_tx, dropped) = mpsc::channel();
        queue_write(&executor, move |_| {
            panic::panic_any(PanicOnDrop(dropped_tx))
        });
        let (cancelled_tx, cancelled) = mpsc::channel();
        queue_write(&executor, move |report| {
            cancelled_tx.send(report.outcome).unwrap();
        });

        let closer = executor.clone();
        let (closed_tx, closed) = mpsc::channel();
        let closer = thread::spawn(move || closed_tx.send(closer.close(timeout)).unwrap());
        assert_eq!(
            cancelled.recv_timeout(timeout).unwrap(),
            Err(IoError::Cancelled)
        );
        // Opaque caught panic payloads are forgotten on shutdown rather than
        // running arbitrary (potentially blocking or panicking) user Drop.
        assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(
            closed.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        release_tx.send(()).unwrap();
        exited.recv_timeout(timeout).unwrap();
        let err = closed.recv_timeout(timeout).unwrap().unwrap_err();
        assert_eq!(err, CloseError::CallbackPanic);
        assert!(!err.is_retryable());
        assert!(err.is_memory_safe_to_unmap());
        closer.join().unwrap();
        assert_eq!(
            executor.close(Duration::ZERO),
            Err(CloseError::CallbackPanic)
        );
    }

    #[test]
    fn close_returns_promptly_if_reaper_spawn_fails_and_a_callback_panics() {
        let (executor, _) = executor_with_worker(|_| {});
        executor.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        let (cancelled_tx, cancelled) = mpsc::channel();
        queue_write(&executor, move |report| {
            cancelled_tx.send(report.outcome).unwrap();
            panic!("cancellation callback panic");
        });

        let timeout = Duration::from_secs(10);
        let started = Instant::now();
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::ReaperFailed);
        assert!(!err.is_retryable());
        assert!(!err.is_memory_safe_to_unmap());
        let elapsed = started.elapsed();
        assert!(elapsed < timeout / 2, "{elapsed:?}");
        assert_eq!(cancelled.try_recv().unwrap(), Err(IoError::Cancelled));
        assert!(!executor.lifecycle.state.lock().threads.is_empty());
        assert_eq!(
            executor.close(Duration::ZERO),
            Err(CloseError::ReaperFailed)
        );
    }

    #[test]
    fn dropping_executor_during_unwind_contains_cancellation_panics() {
        let (executor, _) = executor_with_worker(|shared| dispatch::pace(shared, 1, ALIGNMENT));
        let lifecycle = executor.lifecycle.clone();
        let (dropped_tx, dropped) = mpsc::channel();
        queue_write(&executor, move |_| {
            panic::panic_any(PanicOnDrop(dropped_tx))
        });

        let payload = panic::catch_unwind(AssertUnwindSafe(move || {
            let _executor = executor;
            panic!("outer panic");
        }))
        .unwrap_err();
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"outer panic"));
        assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(
            lifecycle.state.lock().failure,
            Some(CloseError::CallbackPanic)
        );
    }

    #[test]
    fn cancelled_callback_reentrant_close_returns_called_from_callback_and_records_eager_panic() {
        let (executor, exited) = executor_with_worker(|_| {});
        exited.recv_timeout(Duration::from_secs(10)).unwrap();
        let executor = Arc::new(executor);
        let (inner_tx, inner) = mpsc::channel();
        // First callback panics; second callback calls close() re-entrantly.
        // The first panic must be recorded eagerly while the re-entrant close
        // still refuses to certify unmap safety (returns CalledFromCallback).
        queue_write(&executor, move |report| {
            assert_eq!(report.outcome, Err(IoError::Cancelled));
            panic!("first callback panic");
        });
        let callback_executor = executor.clone();
        queue_write(&executor, move |report| {
            assert_eq!(report.outcome, Err(IoError::Cancelled));
            let seen_failure = callback_executor.close_failure();
            let started = Instant::now();
            let result = callback_executor.close(Duration::from_secs(2));
            inner_tx
                .send((seen_failure, result, started.elapsed()))
                .unwrap();
        });
        let (outer_tx, outer) = mpsc::channel();
        let closer = executor.clone();
        let thread = thread::spawn(move || {
            outer_tx
                .send(closer.close(Duration::from_secs(10)))
                .unwrap();
        });
        let (seen_failure, result, elapsed) = inner.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(seen_failure, Some(CloseError::CallbackPanic));
        assert_eq!(result, Err(CloseError::CalledFromCallback));
        assert!(CloseError::CalledFromCallback.is_retryable());
        assert!(!CloseError::CalledFromCallback.is_memory_safe_to_unmap());
        assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
        assert_eq!(
            outer.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(CloseError::CallbackPanic)
        );
        thread.join().unwrap();
        assert_eq!(
            executor.close(Duration::ZERO),
            Err(CloseError::CallbackPanic)
        );
    }

    #[test]
    fn concurrent_cancel_callback_blocks_close_and_reentrant_close_returns_called_from_callback() {
        let timeout = Duration::from_secs(10);
        let (executor, exited) = executor_with_worker(|_| {});
        exited.recv_timeout(timeout).unwrap();
        let executor = Arc::new(executor);
        let (entered_tx, entered) = mpsc::channel();
        let (release_tx, release) = mpsc::channel();
        let (reentrant_tx, reentrant) = mpsc::channel();
        let cb_exec = executor.clone();
        let job_id = executor
            .submit(write_job(), move |report| {
                assert_eq!(report.outcome, Err(IoError::Cancelled));
                entered_tx.send(()).unwrap();
                release.recv_timeout(timeout).unwrap();
                let res = cb_exec.close(Duration::from_secs(2));
                reentrant_tx.send(res).unwrap();
            })
            .unwrap();

        let canceller = executor.clone();
        let cancel_thread = thread::spawn(move || canceller.cancel(job_id));
        entered.recv_timeout(timeout).unwrap();

        // Workers already exited, but the concurrent cancel() callback is still
        // running: close() must NOT certify retirement yet.
        assert_eq!(
            executor.close(Duration::from_millis(20)),
            Err(CloseError::TimedOut)
        );
        release_tx.send(()).unwrap();
        assert_eq!(
            reentrant.recv_timeout(timeout).unwrap(),
            Err(CloseError::CalledFromCallback)
        );
        cancel_thread.join().unwrap();
        assert_eq!(executor.close(timeout), Ok(()));
    }

    #[test]
    fn concurrent_close_times_out_while_cancellation_callbacks_are_running() {
        let (executor, exited) = executor_with_worker(|_| {});
        exited.recv_timeout(Duration::from_secs(10)).unwrap();
        let executor = Arc::new(executor);
        let (entered_tx, entered) = mpsc::channel();
        let (release_tx, release) = mpsc::channel();
        queue_write(&executor, move |_| {
            entered_tx.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(10)).unwrap();
        });
        let closer = executor.clone();
        let thread = thread::spawn(move || closer.close(Duration::from_secs(10)));
        entered.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(
            executor.close(Duration::from_millis(10)),
            Err(CloseError::TimedOut)
        );
        assert_eq!(
            executor.submit(write_job(), |_| {}),
            Err(SubmitError::Closed)
        );
        release_tx.send(()).unwrap();
        assert_eq!(thread.join().unwrap(), Ok(()));
        assert_eq!(executor.close(Duration::ZERO), Ok(()));
    }

    #[test]
    fn a_close_caller_counts_time_spent_in_its_cancellation_callbacks() {
        let (release_tx, release) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| release.recv().unwrap());
        let timeout = Duration::from_millis(5);
        queue_write(&executor, move |_| thread::sleep(timeout));
        let result = executor.close(timeout);
        release_tx.send(()).unwrap();
        assert_eq!(result, Err(CloseError::TimedOut));
        assert_eq!(executor.close(Duration::from_secs(5)), Ok(()));
    }

    #[test]
    fn an_idle_executor_closes_cleanly_during_an_outer_unwind() {
        struct CloseOnDrop(Executor, mpsc::Sender<Result<(), CloseError>>);

        impl Drop for CloseOnDrop {
            fn drop(&mut self) {
                self.1.send(self.0.close(Duration::from_secs(10))).unwrap();
            }
        }

        let (executor, _) = executor_with_worker(|shared| dispatch::pace(shared, 1, ALIGNMENT));
        let (closed_tx, closed) = mpsc::channel();
        let payload = panic::catch_unwind(AssertUnwindSafe(move || {
            let _executor = CloseOnDrop(executor, closed_tx);
            panic!("outer panic");
        }))
        .unwrap_err();
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"outer panic"));
        assert_eq!(closed.recv().unwrap(), Ok(()));
    }

    #[test]
    fn close_can_time_out_after_worker_body_exits_but_before_thread_teardown() {
        struct BlockOnDrop {
            entered: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
            exited: mpsc::Sender<()>,
        }

        impl Drop for BlockOnDrop {
            fn drop(&mut self) {
                let _ = self.entered.send(());
                let _ = self.release.recv();
                let _ = self.exited.send(());
            }
        }

        thread_local! {
            static THREAD_TEARDOWN: RefCell<Option<BlockOnDrop>> = const { RefCell::new(None) };
        }

        let (entered_tx, entered) = mpsc::channel();
        let (release_tx, release) = mpsc::channel();
        let (exited_tx, exited) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| {
            THREAD_TEARDOWN.with(|state| {
                state.replace(Some(BlockOnDrop {
                    entered: entered_tx,
                    release,
                    exited: exited_tx,
                }));
            });
        });
        entered.recv_timeout(Duration::from_secs(10)).unwrap();
        let (result_tx, result) = mpsc::channel();
        let closer = thread::spawn(move || {
            result_tx
                .send(executor.close(Duration::from_millis(50)))
                .unwrap();
        });
        let result = result.recv_timeout(Duration::from_secs(5));
        release_tx.send(()).unwrap();
        exited.recv_timeout(Duration::from_secs(10)).unwrap();
        closer.join().unwrap();
        assert_eq!(result.unwrap(), Err(CloseError::TimedOut));
    }

    #[test]
    fn start_rejects_unmapped_memory_for_both_backends() {
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("ts-disk-start-unmapped-{}", std::process::id()));
        for backend in [Backend::IoUring, Backend::Psync] {
            let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert!(matches!(
                Executor::start(file, &[(0, ALIGNMENT)], start_config(backend)),
                Err(StartError::Memory("region is not mapped"))
            ));
        }
    }

    #[test]
    fn start_rejects_a_region_with_an_unmapped_suffix_for_both_backends() {
        // Reserve enough address space that parallel tests are unlikely to
        // fill the hole. Keep ownership of only the half that stays mapped.
        const HALF: usize = 32 * 1024 * 1024;
        struct Mapping {
            base: *mut libc::c_void,
            len: usize,
        }
        impl Drop for Mapping {
            fn drop(&mut self) {
                // SAFETY: this range is still owned by this mapping.
                unsafe { libc::munmap(self.base, self.len) };
            }
        }
        // SAFETY: mmap creates a new anonymous reservation.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * HALF,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        let mut mapping = Mapping {
            base,
            len: 2 * HALF,
        };
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("ts-disk-start-hole-{}", std::process::id()));
        let files = [Backend::IoUring, Backend::Psync]
            .map(|backend| (backend, DiskFile::create(&path, ALIGNMENT as u64).unwrap()));
        std::fs::remove_file(&path).unwrap();
        // SAFETY: this is the upper half of the reservation we own.
        assert_eq!(
            unsafe { libc::munmap(base.cast::<u8>().add(HALF).cast(), HALF) },
            0
        );
        mapping.len = HALF;
        for (backend, file) in files {
            assert!(matches!(
                Executor::start(file, &[(base as usize, 2 * HALF)], start_config(backend)),
                Err(StartError::Memory("region is not mapped"))
            ));
        }
    }

    fn start_config(backend: Backend) -> ExecutorConfig {
        ExecutorConfig {
            backend,
            queue_depth: 1,
            write_queue_depth: 1,
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: ALIGNMENT as u64,
        }
    }

    #[test]
    fn reaper_spawn_failure_preserves_an_earlier_unretired_failure() {
        let (executor, _) = executor_with_worker(|_| panic!("first worker panic"));
        let timeout = Duration::from_secs(10);
        let lifecycle = &executor.lifecycle;
        let mut state = lifecycle.state.lock();
        let wait =
            lifecycle
                .changed
                .wait_while_for(&mut state, |state| state.failure.is_none(), timeout);
        assert!(!wait.timed_out());
        assert_eq!(state.failure, Some(CloseError::WorkerPanic));
        drop(state);
        executor
            .spawn("test-unretired-worker".to_owned(), |shared| {
                shared.mark_unretired();
            })
            .unwrap();
        let mut state = lifecycle.state.lock();
        let wait = lifecycle.changed.wait_while_for(
            &mut state,
            |state| state.failure == Some(CloseError::WorkerPanic),
            timeout,
        );
        assert!(!wait.timed_out());
        assert_eq!(state.failure, Some(CloseError::Unretired));
        state.reaper_spawn_error = Some(io::Error::from_raw_os_error(libc::EAGAIN));
        drop(state);

        let started = Instant::now();
        assert_eq!(executor.close(timeout), Err(CloseError::Unretired));
        assert!(started.elapsed() < timeout / 2);
        assert_eq!(executor.close_failure(), Some(CloseError::Unretired));
    }

    #[test]
    fn reaper_spawn_failure_overrides_drained_worker_panic_to_unsafe() {
        let (executor, _) = executor_with_worker(|_| panic!("first worker panic"));
        let timeout = Duration::from_secs(10);
        let lifecycle = &executor.lifecycle;
        let mut state = lifecycle.state.lock();
        let wait =
            lifecycle
                .changed
                .wait_while_for(&mut state, |state| state.failure.is_none(), timeout);
        assert!(!wait.timed_out());
        assert_eq!(state.failure, Some(CloseError::WorkerPanic));
        state.reaper_spawn_error = Some(io::Error::from_raw_os_error(libc::EAGAIN));
        drop(state);

        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::ReaperFailed);
        assert!(!err.is_memory_safe_to_unmap());
        assert_eq!(executor.close_failure(), Some(CloseError::ReaperFailed));
    }

    #[test]
    fn worker_close_reports_reaper_failed_before_called_from_worker() {
        let timeout = Duration::from_secs(10);
        let (start_tx, start) = mpsc::channel();
        let (result_tx, result) = mpsc::channel();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let executor = Arc::new(Executor::new(
            shared,
            Pieces::new(&[(ALIGNMENT, ALIGNMENT)]).unwrap(),
            ALIGNMENT as u64,
            ALIGNMENT,
        ));
        let worker_exec = executor.clone();
        executor
            .spawn("test-disk-worker".to_owned(), move |_| {
                start.recv_timeout(timeout).unwrap();
                result_tx.send(worker_exec.close(timeout)).unwrap();
            })
            .unwrap();
        executor.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        start_tx.send(()).unwrap();
        assert_eq!(
            result.recv_timeout(timeout).unwrap(),
            Err(CloseError::ReaperFailed)
        );
        assert_eq!(
            executor.close(Duration::ZERO),
            Err(CloseError::ReaperFailed)
        );
    }

    #[test]
    fn worker_panic_payload_drop_does_not_run_on_reaper_or_deadlock_close() {
        struct CloseOnDrop {
            executor: Arc<Executor>,
            dropped: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Drop for CloseOnDrop {
            fn drop(&mut self) {
                self.dropped
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let _ = self.executor.close(Duration::from_secs(5));
            }
        }

        let timeout = Duration::from_secs(10);
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let executor = Arc::new(Executor::new(
            shared,
            Pieces::new(&[(ALIGNMENT, ALIGNMENT)]).unwrap(),
            ALIGNMENT as u64,
            ALIGNMENT,
        ));
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_exec = executor.clone();
        let worker_dropped = dropped.clone();
        executor
            .spawn("test-opaque-panic-worker".to_owned(), move |_| {
                panic::panic_any(CloseOnDrop {
                    executor: worker_exec,
                    dropped: worker_dropped,
                });
            })
            .unwrap();
        let started = Instant::now();
        assert_eq!(executor.close(timeout), Err(CloseError::WorkerPanic));
        assert!(started.elapsed() < timeout / 2);
        assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn start_failure_joins_earlier_workers_directly_without_reaper() {
        struct ResetHook;
        impl Drop for ResetHook {
            fn drop(&mut self) {
                FAIL_SPAWN_NAME.with(|target| *target.borrow_mut() = None);
            }
        }
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("ts-disk-start-rollback-{}", std::process::id()));
        let memory = crate::memory::Memory::map(ALIGNMENT).unwrap();
        for (backend, queue_depth, fail_on) in [
            (Backend::Psync, 2, "ts-disk-io-1"),
            (Backend::IoUring, 1, "ts-disk-uring"),
        ] {
            let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
            std::fs::remove_file(&path).unwrap();
            let _reset = ResetHook;
            FAIL_SPAWN_NAME.with(|target| *target.borrow_mut() = Some(fail_on.to_owned()));
            let mut config = start_config(backend);
            config.queue_depth = queue_depth;
            let err = Executor::start(file, &[(memory.address(), memory.size())], config)
                .err()
                .expect("start must fail on injected thread EAGAIN");
            assert!(matches!(err, StartError::Thread(_)));
        }

        // Also verify abort_start joins directly even when reaper spawn would fail.
        let (executor, exited) = executor_with_worker(|shared| {
            dispatch::pace(shared, ALIGNMENT as u64, ALIGNMENT);
        });
        executor.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        executor.abort_start();
        exited.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(executor.close(Duration::ZERO), Ok(()));
    }

    #[test]
    fn close_on_workerless_executor_reports_broken_and_unretired_queues() {
        // Broken with no inflight -> BackendBreakdown (safe to unmap).
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let broken_exec = Executor::new(
            shared.clone(),
            Pieces::new(&[(ALIGNMENT, ALIGNMENT)]).unwrap(),
            ALIGNMENT as u64,
            ALIGNMENT,
        );
        let _ = shared.break_down([], []);
        let err = broken_exec.close(Duration::ZERO).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());

        // Inflight abandoned on workerless executor -> Unretired (unsafe).
        let shared2 = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ));
        let unretired_exec = Executor::new(
            shared2.clone(),
            Pieces::new(&[(ALIGNMENT, ALIGNMENT)]).unwrap(),
            ALIGNMENT as u64,
            ALIGNMENT,
        );
        queue_write(&unretired_exec, |_| {});
        {
            let mut queues = shared2.queues.lock();
            queues.release_write();
            assert!(queues.next(shared2.limits).is_some());
        }
        let err = unretired_exec.close(Duration::ZERO).unwrap_err();
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_memory_safe_to_unmap());
    }

    #[test]
    fn unretired_overrides_callback_panic_to_unsafe() {
        let timeout = Duration::from_secs(10);
        let (release_tx, release) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |shared| {
            release.recv_timeout(timeout).unwrap();
            shared.mark_unretired();
        });
        let executor = Arc::new(executor);
        let (panicked_tx, panicked) = mpsc::channel();
        queue_write(&executor, move |_| {
            panicked_tx.send(()).unwrap();
            panic!("callback panic before unretired worker exits");
        });
        let closer = executor.clone();
        let handle = thread::spawn(move || closer.close(timeout));
        panicked.recv_timeout(timeout).unwrap();
        release_tx.send(()).unwrap();
        let err = handle.join().unwrap().unwrap_err();
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_memory_safe_to_unmap());
    }

    #[test]
    fn retain_until_retired_releases_on_safe_close_and_keeps_on_timeout_and_unsafe_drop() {
        let timeout = Duration::from_secs(10);
        // 1. Held across TimedOut, released once close() confirms retirement.
        let (release_tx, release) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| release.recv().unwrap());
        let lease = Arc::new(());
        let weak = Arc::downgrade(&lease);
        executor.retain_until_retired(lease);
        assert_eq!(executor.close(Duration::ZERO), Err(CloseError::TimedOut));
        assert!(weak.upgrade().is_some());
        release_tx.send(()).unwrap();
        assert_eq!(executor.close(timeout), Ok(()));
        assert!(weak.upgrade().is_none());

        // 2. Retained across Drop when shutdown fails with ReaperFailed / Unretired.
        let (executor2, _) = executor_with_worker(|_| {});
        executor2.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        let lease2 = Arc::new(());
        let weak2 = Arc::downgrade(&lease2);
        executor2.retain_until_retired(lease2);
        assert_eq!(executor2.close(timeout), Err(CloseError::ReaperFailed));
        assert!(weak2.upgrade().is_some());
        drop(executor2);
        assert!(weak2.upgrade().is_some());
    }

    #[test]
    fn cancel_callback_panic_records_callback_panic_for_later_close() {
        let timeout = Duration::from_secs(10);
        let (executor, _) = executor_with_worker(|_| {});
        let job = executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                |_| {
                    panic!("synchronous cancel callback panic");
                },
            )
            .unwrap();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor.cancel(job);
        }));
        assert!(caught.is_err());
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::CallbackPanic);
        assert!(err.is_memory_safe_to_unmap());
    }

    #[test]
    fn panicking_lease_destructor_is_contained_during_unwind_drop() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("lease destructor panic");
            }
        }
        let sibling_lease = Arc::new(());
        let sibling_weak = Arc::downgrade(&sibling_lease);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let (executor, _) = executor_with_worker(|_| {});
            executor.retain_until_retired(PanicOnDrop);
            executor.retain_until_retired(sibling_lease);
            panic!("outer panic while dropping executor");
        }));
        assert!(caught.is_err());
        assert!(
            sibling_weak.upgrade().is_none(),
            "sibling leases must still drop even if an earlier lease destructor panics"
        );
    }

    #[test]
    fn reaper_spawn_failure_logs_outside_lifecycle_lock_allowing_reentrant_close() {
        struct ReentrantCloseSubscriber {
            executor: Arc<Executor>,
            nested_result: Mutex<Option<Result<(), CloseError>>>,
        }
        impl tracing::Subscriber for ReentrantCloseSubscriber {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, _event: &tracing::Event<'_>) {
                let mut slot = self.nested_result.lock();
                if slot.is_none() {
                    *slot = Some(self.executor.close(Duration::ZERO));
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let (executor, _) = executor_with_worker(|shared| {
            dispatch::pace(shared, ALIGNMENT as u64, ALIGNMENT);
        });
        let executor = Arc::new(executor);
        executor.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        let subscriber = Arc::new(ReentrantCloseSubscriber {
            executor: executor.clone(),
            nested_result: Mutex::new(None),
        });
        let outer = tracing::subscriber::with_default(subscriber.clone(), || {
            executor.close(Duration::from_secs(5))
        });
        assert_eq!(outer, Err(CloseError::ReaperFailed));
        assert_eq!(
            *subscriber.nested_result.lock(),
            Some(Err(CloseError::ReaperFailed))
        );
    }

    #[test]
    fn close_forgets_secondary_blocking_panic_payload_before_running_later_callbacks() {
        struct BlockingDrop {
            wait_for_third: mpsc::Receiver<()>,
        }
        impl Drop for BlockingDrop {
            fn drop(&mut self) {
                let _ = self.wait_for_third.recv();
            }
        }

        let (executor, _) = executor_with_worker(|_| {});
        let (third_tx, third_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();

        // Callback 1 panics with a string; callback 2 panics with a payload
        // whose Drop waits for callback 3. Callback 2's opaque payload must be
        // forgotten so callback 3 still runs and close() does not deadlock.
        queue_write(&executor, |_| panic!("first callback panic"));
        queue_write(&executor, move |_| {
            panic::panic_any(BlockingDrop {
                wait_for_third: third_rx,
            });
        });
        queue_write(&executor, move |report| {
            let _ = third_tx.send(());
            done_tx.send(report.outcome).unwrap();
        });

        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::CallbackPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert_eq!(done_rx.try_recv().unwrap(), Err(IoError::Cancelled));
    }

    #[test]
    fn exit_notice_forgets_blocking_opaque_cancellation_panic_payload() {
        struct BlockingDrop {
            wait_for_close: mpsc::Receiver<()>,
        }
        impl Drop for BlockingDrop {
            fn drop(&mut self) {
                let _ = self.wait_for_close.recv();
            }
        }

        let (go_tx, go_rx) = mpsc::channel();
        let (close_done_tx, close_done_rx) = mpsc::channel();
        let (second_tx, second_rx) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| {
            go_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            panic!("worker panicked into ExitNotice");
        });

        queue_write(&executor, move |_| {
            panic::panic_any(BlockingDrop {
                wait_for_close: close_done_rx,
            });
        });
        queue_write(&executor, move |report| {
            second_tx.send(report.outcome).unwrap();
        });

        go_tx.send(()).unwrap();
        assert_eq!(
            second_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(IoError::Cancelled)
        );
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        let _ = close_done_tx.send(());
    }

    #[test]
    fn retryable_executor_drop_releases_leases_after_clean_retirement_and_leaks_on_unretired() {
        // 1. Worker thread drops the last Arc<Executor> -> CalledFromWorker
        //    during Drop, then exits cleanly -> reaper releases attached lease.
        {
            let (ready_tx, ready_rx) = mpsc::channel();
            let (drop_tx, drop_rx) = mpsc::channel::<Arc<Executor>>();
            let (executor, _) = executor_with_worker(move |shared| {
                let exec = drop_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                ready_tx.send(()).unwrap();
                drop(exec);
                assert!(shared.queues.lock().closing());
            });
            let lease = Arc::new(());
            let lease_lifetime = Arc::downgrade(&lease);
            executor.retain_until_retired(lease);
            let executor = Arc::new(executor);
            drop_tx.send(executor).unwrap();
            ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while lease_lifetime.upgrade().is_some() {
                assert!(
                    Instant::now() < deadline,
                    "reaper must release leases after worker-side retryable Drop retires cleanly"
                );
                thread::sleep(Duration::from_millis(5));
            }
        }

        // 2. Timed-out Executor::drop keeps leases until the worker exits cleanly,
        //    then the reaper releases them.
        {
            let (release_tx, release_rx) = mpsc::channel();
            let (executor, _) = executor_with_worker(move |_| {
                release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            });
            let lease = Arc::new(());
            let lease_lifetime = Arc::downgrade(&lease);
            executor.retain_until_retired(lease);
            executor.lifecycle.state.lock().drop_timeout = Some(Duration::from_millis(10));
            drop(executor);
            // Worker is still alive, so the lease must remain held.
            assert!(lease_lifetime.upgrade().is_some());
            release_tx.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while lease_lifetime.upgrade().is_some() {
                assert!(
                    Instant::now() < deadline,
                    "reaper must release leases after timed-out Drop retires cleanly"
                );
                thread::sleep(Duration::from_millis(5));
            }
        }

        // 3. Timed-out Executor::drop whose worker subsequently marks Unretired
        //    retains the lease permanently even after the reaper finishes.
        {
            let (release_tx, release_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let (executor, _) = executor_with_worker(move |shared| {
                release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                shared.mark_unretired();
                done_tx.send(()).unwrap();
            });
            let lifecycle = executor.lifecycle.clone();
            let lease = Arc::new(());
            let lease_lifetime = Arc::downgrade(&lease);
            executor.retain_until_retired(lease);
            executor.lifecycle.state.lock().drop_timeout = Some(Duration::from_millis(10));
            drop(executor);
            release_tx.send(()).unwrap();
            done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while lifecycle.state.lock().shutdown != Shutdown::Closed {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(lifecycle.state.lock().failure, Some(CloseError::Unretired));
            assert!(
                lease_lifetime.upgrade().is_some(),
                "reaper must keep leases alive permanently when retirement ends in Unretired"
            );
        }
    }

    #[test]
    fn reentrant_close_in_reaper_worker_panic_subscriber_does_not_stall() {
        const SUBPROCESS_ENV: &str = "TS_DISK_RUN_REAPER_SUBSCRIBER_SUBPROCESS";
        if std::env::var_os(SUBPROCESS_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "executor::tests::reentrant_close_in_reaper_worker_panic_subscriber_does_not_stall",
                    "--nocapture",
                ])
                .env(SUBPROCESS_ENV, "1")
                .output()
                .expect("spawn isolated reaper subscriber subprocess");
            assert!(
                output.status.success(),
                "isolated reaper subscriber test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        struct ReaperReentrantCloseSubscriber {
            executor: Mutex<Option<Arc<Executor>>>,
            nested: Mutex<Option<(Result<(), CloseError>, Duration)>>,
        }
        impl tracing::Subscriber for ReaperReentrantCloseSubscriber {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                if *event.metadata().level() != tracing::Level::ERROR {
                    return;
                }
                let exec = self.executor.lock().clone();
                if let Some(exec) = exec {
                    let slot = self.nested.lock();
                    if slot.is_none() {
                        // Drop the lock before calling close() in case close logs.
                        drop(slot);
                        let started = Instant::now();
                        let res = exec.close(Duration::from_secs(5));
                        let elapsed = started.elapsed();
                        *self.nested.lock() = Some((res, elapsed));
                    }
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let subscriber = Arc::new(ReaperReentrantCloseSubscriber {
            executor: Mutex::new(None),
            nested: Mutex::new(None),
        });
        tracing::subscriber::set_global_default(subscriber.clone()).unwrap();

        let (go_tx, go_rx) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| {
            go_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            panic!("worker panic observed by reaper subscriber");
        });
        let executor = Arc::new(executor);
        *subscriber.executor.lock() = Some(executor.clone());
        go_tx.send(()).unwrap();
        let outer = executor.close(Duration::from_secs(5));
        assert_eq!(outer, Err(CloseError::WorkerPanic));
        let deadline = Instant::now() + Duration::from_secs(5);
        let (nested_result, nested_elapsed) = loop {
            if let Some(result) = *subscriber.nested.lock() {
                break result;
            }
            assert!(
                Instant::now() < deadline,
                "reaper must emit worker-panic diagnostic event"
            );
            thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(nested_result, Err(CloseError::WorkerPanic));
        assert!(
            nested_elapsed < Duration::from_secs(2),
            "reentrant close inside reaper diagnostic must not stall (took {nested_elapsed:?})"
        );
        // Release subscriber's executor reference before process exit.
        *subscriber.executor.lock() = None;
    }

    #[test]
    fn reaper_failed_drop_forgets_unjoined_worker_handles_with_blocking_panic_payload() {
        struct BlockingDrop {
            never_sent: mpsc::Receiver<()>,
        }
        impl Drop for BlockingDrop {
            fn drop(&mut self) {
                let _ = self.never_sent.recv();
            }
        }

        let (_keep_tx, never_sent) = mpsc::channel();
        let (panicked_tx, panicked_rx) = mpsc::channel();
        let (executor, _) = executor_with_worker(move |_| {
            panicked_tx.send(()).unwrap();
            panic::panic_any(BlockingDrop { never_sent });
        });
        panicked_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        // Wait until ExitNotice has recorded the worker panic so the thread has
        // already stashed its BlockingDrop payload in the JoinHandle packet.
        let deadline = Instant::now() + Duration::from_secs(10);
        while executor.lifecycle.state.lock().failure != Some(CloseError::WorkerPanic) {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
        }
        executor.lifecycle.state.lock().reaper_spawn_error =
            Some(io::Error::from_raw_os_error(libc::EAGAIN));
        let started = Instant::now();
        drop(executor);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "Executor::drop on ReaperFailed must forget unjoined JoinHandles instead of dropping opaque panic payloads"
        );
    }
}
