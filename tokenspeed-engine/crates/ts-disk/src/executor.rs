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
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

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

/// The executor did not stop in time: some request never retired, so the
/// memory it names may still be written.
#[derive(Debug, thiserror::Error)]
#[error("disk I/O did not retire before the deadline; its memory must stay mapped")]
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
    fn split(&self, io: Io, direction: Direction, max_io_bytes: usize) -> Option<Vec<Chunk>> {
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
    /// The threads and their exit notices; `close` takes them once. The
    /// executor is shared (a Disk tier and its peer pushes submit to it), so
    /// closing takes `&self`.
    lifecycle: Mutex<Lifecycle>,
}

struct Lifecycle {
    threads: Vec<thread::JoinHandle<()>>,
    worker_ids: Vec<thread::ThreadId>,
    exited: Option<mpsc::Receiver<()>>,
    closing: bool,
    closed: bool,
    #[cfg(test)]
    on_exit_wait: Option<Box<dyn FnOnce() + Send>>,
}

impl Executor {
    /// Start running jobs between `file` and `memory`, a list of `(address,
    /// size)` regions. The regions must stay mapped until [`Executor::close`]
    /// returns `Ok`, or for the process if it fails; jobs may write any of
    /// them.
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
        let shared = Arc::new(Shared::new(limits, eventfd));
        let (exit_tx, exited) = mpsc::channel();
        let executor = Self {
            shared: shared.clone(),
            pieces: pieces.clone(),
            file_size: file.size(),
            max_io_bytes: config.max_io_bytes,
            lifecycle: Mutex::new(Lifecycle {
                threads: Vec::new(),
                worker_ids: Vec::new(),
                exited: Some(exited),
                closing: false,
                closed: false,
                #[cfg(test)]
                on_exit_wait: None,
            }),
        };
        // From here on, a failed start closes what already runs.
        let spawn = |name: String, body: Box<dyn FnOnce() + Send>| {
            let notice = ExitNotice(exit_tx.clone());
            let mut lifecycle = executor.lifecycle.lock();
            let handle = thread::Builder::new()
                .name(name)
                .spawn(move || {
                    let _notice = notice;
                    body();
                })
                .map_err(StartError::Thread)?;
            lifecycle.worker_ids.push(handle.thread().id());
            lifecycle.threads.push(handle);
            Ok(())
        };
        match config.backend {
            Backend::IoUring => {
                let ring =
                    uring::Ring::new(&file, &pieces, config.queue_depth, config.max_io_bytes)
                        .map_err(StartError::Ring)?;
                let (shared, file) = (shared.clone(), file.clone());
                spawn(
                    "ts-disk-uring".to_owned(),
                    Box::new(move || {
                        ring.run(&shared);
                        // The file stays open while the ring has it.
                        drop(file);
                    }),
                )?;
            }
            Backend::Psync => {
                let max_io_bytes = config.max_io_bytes;
                for index in 0..config.queue_depth {
                    let (shared, file) = (shared.clone(), file.clone());
                    spawn(
                        format!("ts-disk-io-{index}"),
                        Box::new(move || psync::run(&shared, &file, max_io_bytes)),
                    )?;
                }
            }
        }
        let rate = config.write_bytes_per_second;
        let max_io_bytes = config.max_io_bytes;
        spawn(
            "ts-disk-pacer".to_owned(),
            Box::new(move || dispatch::pace(&shared, rate, max_io_bytes)),
        )?;
        Ok(executor)
    }

    #[cfg(test)]
    pub(super) fn new(
        shared: Arc<Shared>,
        pieces: Pieces,
        file_size: u64,
        max_io_bytes: usize,
    ) -> Self {
        let (_, exited) = mpsc::channel();
        Self {
            shared,
            pieces,
            file_size,
            max_io_bytes,
            lifecycle: Mutex::new(Lifecycle {
                threads: Vec::new(),
                worker_ids: Vec::new(),
                exited: Some(exited),
                closing: false,
                closed: false,
                #[cfg(test)]
                on_exit_wait: None,
            }),
        }
    }

    /// Queue `job`; `done` runs once with its report, after every request
    /// it issued retired, on an executor thread or during [`Self::cancel`] or
    /// [`Self::close`], so it must be quick.
    pub fn submit(
        &self,
        job: Job,
        done: impl FnOnce(JobReport) + Send + 'static,
    ) -> Result<JobId, SubmitError> {
        let chunks = self.split_job(&job)?;
        let mut queues = self.shared.queues.lock();
        if queues.closing() {
            drop(queues);
            return Err(SubmitError::Closed);
        }
        let id = queues.admit(job.direction, chunks, Box::new(done), Instant::now());
        drop(queues);
        self.shared.wake();
        Ok(JobId(id))
    }

    /// Validate every job before changing the queue. Assign contiguous job IDs
    /// in input order under one queue lock, then notify the backend once via
    /// `wake()`.
    /// An empty batch succeeds without locking or notifying, even after closing.
    ///
    /// On `Ok(ids)`, each callback runs once after its issued requests retire
    /// unless a fatal backend breakdown leaves issued kernel requests unretired.
    /// Callbacks can run on an executor thread or during [`Self::cancel`] or
    /// [`Self::close`], so they must be quick. On `Err`, no jobs are queued
    /// and the callbacks are dropped without being invoked.
    pub fn submit_batch<F>(
        &self,
        jobs: impl IntoIterator<Item = (Job, F)>,
    ) -> Result<Vec<JobId>, SubmitError>
    where
        F: FnOnce(JobReport) + Send + 'static,
    {
        self.submit_batch_inner(jobs, None)
    }

    /// Like [`Self::submit_batch`], but gates both admission and chunk issue on
    /// `should_issue`. After validating and splitting every job, `should_issue`
    /// is evaluated outside the queue lock: if it returns `false`, no jobs are
    /// queued, no backend wake is issued, callbacks and the gate are dropped
    /// outside the queue lock, and `Ok(Vec::new())` is returned. If it returns
    /// `true`, the gate is attached to every admitted job and rechecked outside
    /// the queue lock whenever the pacer inspects the backlog head or a backend
    /// worker claims a queued chunk for issue (or retries a partial/transient
    /// chunk); once it returns `false` (or panics), remaining queued chunks of
    /// that job are discarded without entering the kernel, and once any
    /// previously claimed chunks retire the job reports [`IoError::Cancelled`]
    /// unless a claimed chunk recorded an I/O error (which takes precedence
    /// over cancellation). `should_issue` runs on submitter, pacer, and worker
    /// threads, so it must be fast.
    pub fn submit_batch_if<F>(
        &self,
        jobs: impl IntoIterator<Item = (Job, F)>,
        should_issue: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Result<Vec<JobId>, SubmitError>
    where
        F: FnOnce(JobReport) + Send + 'static,
    {
        self.submit_batch_inner(jobs, Some(dispatch::IssueGate::new(should_issue)))
    }

    fn submit_batch_inner<F>(
        &self,
        jobs: impl IntoIterator<Item = (Job, F)>,
        should_issue: Option<dispatch::IssueGate>,
    ) -> Result<Vec<JobId>, SubmitError>
    where
        F: FnOnce(JobReport) + Send + 'static,
    {
        // Bind before `queues` so any unadmitted gate drops outside the queue
        // lock (panic isolation lives inside `IssueGate`'s final-owner Drop).
        let mut should_issue = should_issue;
        let prepared = jobs
            .into_iter()
            .map(|(job, done)| {
                let chunks = self.split_job(&job)?;
                Ok((job.direction, chunks, Box::new(done) as dispatch::Done))
            })
            .collect::<Result<Vec<_>, SubmitError>>()?;
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(gate) = should_issue.as_ref() {
            if self.shared.queues.lock().closing() {
                return Err(SubmitError::Closed);
            }
            match dispatch::eval_gate_catching(gate) {
                Ok(true) => {}
                Ok(false) => return Ok(Vec::new()),
                Err(payload) => {
                    dispatch::drop_gate_panic(payload);
                    return Ok(Vec::new());
                }
            }
        }
        let mut submitted = Vec::with_capacity(prepared.len());
        let mut queues = self.shared.queues.lock();
        if queues.closing() {
            drop(queues);
            return Err(SubmitError::Closed);
        }
        let now = Instant::now();
        let last_idx = prepared.len() - 1;
        for (idx, (direction, chunks, done)) in prepared.into_iter().enumerate() {
            let gate = if idx == last_idx {
                should_issue.take()
            } else {
                should_issue.clone()
            };
            submitted.push(JobId(
                queues.admit_gated(direction, chunks, done, gate, now),
            ));
        }
        drop(queues);
        self.shared.wake();
        Ok(submitted)
    }

    fn split_job(&self, job: &Job) -> Result<Vec<Chunk>, SubmitError> {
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
        Ok(chunks)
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

    /// Whether the backend broke down: it can no longer reap what it issued,
    /// so those jobs never report and their memory stays held.
    pub fn broken(&self) -> bool {
        self.shared.queues.lock().broken()
    }

    /// Cancel what is queued, wait up to `timeout` for what is in flight to
    /// retire, and stop the threads (a `timeout` that exceeds the representable
    /// [`Instant`] range waits without a deadline). On failure the threads are
    /// left running and the memory must stay mapped.
    ///
    /// Calls from an executor worker thread, concurrent or re-entrant calls
    /// while another `close` is in progress, and calls after an earlier
    /// timeout fail closed by returning `Err(CloseError)` immediately; a worker
    /// call does not take shutdown ownership from an external closer.
    pub fn close(&self, timeout: Duration) -> Result<(), CloseError> {
        let current = thread::current().id();
        #[cfg(test)]
        let on_exit_wait;
        let (finished, threads, exited) = {
            let mut lifecycle = self.lifecycle.lock();
            if lifecycle.closed {
                return Ok(());
            }
            if lifecycle.closing || lifecycle.worker_ids.contains(&current) {
                return Err(CloseError);
            }
            lifecycle.closing = true;
            let threads = std::mem::take(&mut lifecycle.threads);
            let exited = lifecycle.exited.take();
            #[cfg(test)]
            {
                on_exit_wait = lifecycle.on_exit_wait.take();
            }
            let finished = self.shared.queues.lock().close();
            (finished, threads, exited)
        };
        self.shared.wake();
        dispatch::report(finished);
        #[cfg(test)]
        if let Some(hook) = on_exit_wait {
            hook();
        }
        let deadline = Instant::now().checked_add(timeout);
        if let Some(exited) = exited {
            for _ in 0..threads.len() {
                let timed_out = match deadline {
                    Some(deadline) => {
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        exited.recv_timeout(remaining).is_err()
                    }
                    None => exited.recv().is_err(),
                };
                if timed_out {
                    // Leave the threads: they hold the file and finish when the
                    // kernel retires their requests.
                    return Err(CloseError);
                }
            }
        }
        for thread in threads {
            let _ = thread.join();
        }
        self.lifecycle.lock().closed = true;
        Ok(())
    }
}

/// Tells `close` a thread ended, however it ended.
struct ExitNotice(mpsc::Sender<()>);

impl Drop for ExitNotice {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        let current = thread::current().id();
        let worker_drop = {
            let mut lifecycle = self.lifecycle.lock();
            if !lifecycle.closed && !lifecycle.closing && lifecycle.worker_ids.contains(&current) {
                // The last external owner is already gone: close queues and
                // wake all threads without joining from this worker thread so
                // every worker and the pacer exit cleanly.
                lifecycle.closing = true;
                let _ = std::mem::take(&mut lifecycle.threads);
                let _ = lifecycle.exited.take();
                Some(self.shared.queues.lock().close())
            } else {
                None
            }
        };
        if let Some(finished) = worker_drop {
            self.shared.wake();
            dispatch::report(finished);
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracing::error!(
                    "disk executor dropped on a worker thread; closing queues without joining"
                );
            })) {
                dispatch::drop_panic_payload(payload);
            }
            return;
        }
        if self.close(Duration::from_secs(60)).is_err() {
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracing::error!("disk I/O did not retire; leaving its threads and memory");
            })) {
                dispatch::drop_panic_payload(payload);
            }
        }
    }
}

fn new_eventfd() -> io::Result<OwnedFd> {
    // SAFETY: eventfd returns a fresh descriptor or -1.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a descriptor this function just created.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;
    use parking_lot::Condvar;
    use std::os::fd::AsRawFd;
    use std::sync::atomic::{AtomicBool, Ordering};

    // Drive the real queues explicitly so wake counts and cancellation do not
    // depend on a backend thread winning a race with the test.
    fn idle_executor(memory: &Memory) -> Executor {
        Executor::new(
            Arc::new(Shared::new(
                Limits {
                    depth: 8,
                    write_depth: 4,
                },
                Some(new_eventfd().unwrap()),
            )),
            Pieces::new(&[(memory.address(), memory.size())]).unwrap(),
            memory.size() as u64,
            ALIGNMENT,
        )
    }

    fn wake_count(executor: &Executor) -> u64 {
        let fd = executor.shared.eventfd.as_ref().unwrap().as_raw_fd();
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: poll receives one live descriptor and a writable pollfd.
        let ready = unsafe { libc::poll(&mut poll, 1, 0) };
        assert!(ready >= 0);
        if ready == 0 {
            return 0;
        }
        let mut count = 0u64;
        // SAFETY: this eventfd is readable and count is an eight-byte buffer.
        assert_eq!(
            unsafe { libc::read(fd, (&mut count as *mut u64).cast(), 8) },
            8
        );
        count
    }

    fn page_job(memory: &Memory, page: usize, direction: Direction) -> Job {
        Job {
            direction,
            ios: vec![Io {
                file_offset: (page * ALIGNMENT) as u64,
                address: memory.address() + page * ALIGNMENT,
                len: ALIGNMENT,
            }],
        }
    }

    struct LockQueuesOnDrop {
        shared: Arc<Shared>,
        returned: mpsc::Sender<(usize, bool)>,
        slot: usize,
    }

    impl Drop for LockQueuesOnDrop {
        fn drop(&mut self) {
            let queues = self.shared.queues.try_lock();
            let _ = self.returned.send((self.slot, queues.is_some()));
        }
    }

    fn guarded_callback(
        executor: &Executor,
        returned: &mpsc::Sender<(usize, bool)>,
        invoked: &Arc<AtomicBool>,
        slot: usize,
    ) -> impl FnOnce(JobReport) + Send + 'static {
        let guard = LockQueuesOnDrop {
            shared: executor.shared.clone(),
            returned: returned.clone(),
            slot,
        };
        let invoked = invoked.clone();
        move |_: JobReport| {
            invoked.store(true, Ordering::SeqCst);
            drop(guard);
            panic!("a rejected callback ran");
        }
    }

    #[test]
    fn shutdown_submissions_drop_callbacks_outside_the_lock() {
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        for broken in [false, true] {
            let executor = idle_executor(&memory);
            let (issued_tx, issued_rx) = mpsc::channel();
            let issued = if broken {
                let (finished, abandoned_gates) = executor.shared.queues.lock().break_down();
                dispatch::report(finished);
                drop(abandoned_gates);
                None
            } else {
                // Begin shutdown while an issued read still has to retire.
                let id = executor
                    .submit(page_job(&memory, 0, Direction::Read), move |report| {
                        issued_tx.send(report.outcome).unwrap();
                    })
                    .unwrap();
                assert_eq!(id, JobId(1));
                assert_eq!(wake_count(&executor), 1);
                let mut queues = executor.shared.queues.lock();
                let chunk = queues.next(executor.shared.limits).unwrap();
                assert!(queues.close().is_empty());
                Some(chunk)
            };
            let before = executor.pressure();
            let (returned, slots) = mpsc::channel();
            let invoked = Arc::new(AtomicBool::new(false));
            let job = page_job(&memory, 1, Direction::Read);
            assert_eq!(
                executor.submit(
                    job.clone(),
                    guarded_callback(&executor, &returned, &invoked, 0)
                ),
                Err(SubmitError::Closed)
            );
            assert_eq!(
                executor.submit_batch([
                    (
                        job.clone(),
                        guarded_callback(&executor, &returned, &invoked, 1)
                    ),
                    (
                        job.clone(),
                        guarded_callback(&executor, &returned, &invoked, 2)
                    ),
                ]),
                Err(SubmitError::Closed)
            );
            assert_eq!(executor.pressure().jobs, before.jobs);
            assert_eq!(executor.pressure().queued_read_bytes, 0);
            assert_eq!(wake_count(&executor), 0);
            let mut returned_slots: Vec<_> = slots.try_iter().collect();
            returned_slots.sort_unstable();
            assert_eq!(returned_slots, [(0, true), (1, true), (2, true)]);
            assert!(!invoked.load(Ordering::Acquire));
            if let Some(chunk) = issued {
                let finished = executor.shared.queues.lock().finish(chunk, Ok(()));
                dispatch::report(finished.into_iter().collect());
                assert_eq!(issued_rx.try_recv().unwrap(), Err(IoError::Cancelled));
            }
            executor.close(Duration::from_secs(1)).unwrap();
            assert_eq!(wake_count(&executor), 1);
            assert_eq!(
                executor.submit_batch([(job, guarded_callback(&executor, &returned, &invoked, 3))]),
                Err(SubmitError::Closed)
            );
            assert_eq!(slots.try_recv().unwrap(), (3, true));
            assert!(!invoked.load(Ordering::Acquire));
            assert_eq!(executor.pressure(), Pressure::default());
            assert_eq!(wake_count(&executor), 0);
        }
    }

    #[test]
    fn submit_batch_notifies_eventfd_once_and_wakes_all_waiters_for_one_job() {
        const TIMEOUT: Duration = Duration::from_secs(5);
        let memory = Memory::map(ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);
        let (tx, rx) = mpsc::channel();
        let ids = thread::scope(|scope| {
            let (parked_tx, parked) = mpsc::channel();
            let shared = &executor.shared;
            for _ in 0..2 {
                let parked_tx = parked_tx.clone();
                scope.spawn(move || {
                    let mut queues = shared.queues.lock();
                    // Submission takes this lock after both waiters release it.
                    parked_tx.send(()).unwrap();
                    let wake =
                        shared
                            .work
                            .wait_while_for(&mut queues, |queues| queues.drained(), TIMEOUT);
                    assert!(!wake.timed_out(), "batch submission must wake both waiters");
                    assert!(!queues.drained());
                });
            }
            for _ in 0..2 {
                parked.recv_timeout(TIMEOUT).unwrap();
            }
            executor
                .submit_batch([(
                    page_job(&memory, 0, Direction::Read),
                    move |report: JobReport| {
                        tx.send(report.outcome).unwrap();
                    },
                )])
                .unwrap()
        });
        assert_eq!(ids, [JobId(1)]);
        assert_eq!(wake_count(&executor), 1);
        executor.cancel(ids[0]);
        assert_eq!(rx.try_recv().unwrap(), Err(IoError::Cancelled));
    }

    #[test]
    fn submit_batch_wakes_once_and_cancels_jobs_independently() {
        let memory = Memory::map(4 * ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);
        let (tx, rx) = mpsc::channel();
        let jobs = (0..3).map(|page| {
            let tx = tx.clone();
            (
                page_job(&memory, page, Direction::Read),
                move |report: JobReport| {
                    tx.send((page, report.outcome)).unwrap();
                },
            )
        });
        let ids = executor.submit_batch(jobs).unwrap();
        assert_eq!(ids, vec![JobId(1), JobId(2), JobId(3)]);
        assert_eq!(wake_count(&executor), 1);
        assert_eq!(executor.pressure().jobs, 3);
        executor.cancel(ids[1]);
        assert_eq!(rx.try_recv().unwrap(), (1, Err(IoError::Cancelled)));
        let mut finished = Vec::new();
        {
            let mut queues = executor.shared.queues.lock();
            while let Some(chunk) = queues.next(executor.shared.limits) {
                finished.extend(queues.finish(chunk, Ok(())));
            }
        }
        dispatch::report(finished);
        assert_eq!(rx.try_recv().unwrap(), (0, Ok(())));
        assert_eq!(rx.try_recv().unwrap(), (2, Ok(())));
        assert!(rx.try_recv().is_err());
        assert_eq!(executor.pressure().jobs, 0);
        assert_eq!(executor.stats().read_jobs, 2);
        assert_eq!(executor.stats().cancelled_jobs, 1);
    }

    #[test]
    fn submit_batch_rejects_invalid_middle_job_atomically() {
        let memory = Memory::map(4 * ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);
        let valid = page_job(&memory, 0, Direction::Read);
        let io = valid.ios[0];
        let invalid = [
            (
                Job {
                    direction: Direction::Read,
                    ios: Vec::new(),
                },
                SubmitError::Empty,
            ),
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![Io { len: 1, ..io }],
                },
                SubmitError::Misaligned(Io { len: 1, ..io }),
            ),
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: memory.size() as u64,
                        ..io
                    }],
                },
                SubmitError::PastFile(Io {
                    file_offset: memory.size() as u64,
                    ..io
                }),
            ),
            (
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        address: memory.address() + memory.size(),
                        ..io
                    }],
                },
                SubmitError::Unregistered(Io {
                    address: memory.address() + memory.size(),
                    ..io
                }),
            ),
        ];
        for (invalid, error) in invalid {
            let (returned, slots) = mpsc::channel();
            let invoked = Arc::new(AtomicBool::new(false));
            let jobs: Vec<_> = [valid.clone(), invalid, valid.clone()]
                .into_iter()
                .enumerate()
                .map(|(slot, job)| (job, guarded_callback(&executor, &returned, &invoked, slot)))
                .collect();
            assert_eq!(executor.submit_batch(jobs), Err(error));
            assert_eq!(executor.pressure().jobs, 0);
            assert_eq!(executor.pressure().queued_read_bytes, 0);
            assert_eq!(wake_count(&executor), 0);
            let mut returned: Vec<_> = slots.try_iter().collect();
            returned.sort_unstable();
            assert_eq!(returned, vec![(0, true), (1, true), (2, true)]);
            assert!(!invoked.load(Ordering::Acquire));
        }
    }

    #[test]
    fn submit_batch_shutdown_reports_every_queued_job() {
        let memory = Memory::map(3 * ALIGNMENT).unwrap();
        for broken in [false, true] {
            let executor = idle_executor(&memory);
            let (tx, rx) = mpsc::channel();
            let jobs = (0..3).map(|page| {
                let tx = tx.clone();
                (
                    page_job(&memory, page, Direction::Read),
                    move |report: JobReport| {
                        tx.send((page, report.outcome)).unwrap();
                    },
                )
            });
            executor.submit_batch(jobs).unwrap();
            assert_eq!(wake_count(&executor), 1);
            if broken {
                let (finished, abandoned_gates) = executor.shared.queues.lock().break_down();
                dispatch::report(finished);
                drop(abandoned_gates);
            } else {
                executor.close(Duration::from_secs(1)).unwrap();
            }
            for page in 0..3 {
                assert_eq!(rx.try_recv().unwrap(), (page, Err(IoError::Cancelled)));
            }
            assert!(rx.try_recv().is_err());
            assert_eq!(executor.pressure().jobs, 0);
            assert_eq!(executor.stats().cancelled_jobs, 3);
        }
    }

    #[test]
    fn submit_batch_empty_closed_and_broken() {
        let empty_jobs = std::iter::empty::<(Job, fn(JobReport))>;
        let memory = Memory::map(ALIGNMENT).unwrap();
        for broken in [false, true] {
            let executor = Arc::new(idle_executor(&memory));
            let queues = executor.shared.queues.lock();
            let (tx, rx) = mpsc::channel();
            let submitter = executor.clone();
            let thread = thread::spawn(move || {
                tx.send(submitter.submit_batch(empty_jobs())).unwrap();
            });
            // Empty submission must finish while another thread owns the lock.
            let empty = rx.recv_timeout(Duration::from_secs(2));
            drop(queues);
            thread.join().unwrap();
            assert_eq!(empty.unwrap(), Ok(Vec::new()));
            assert_eq!(wake_count(&executor), 0);
            if broken {
                let (finished, abandoned_gates) = executor.shared.queues.lock().break_down();
                dispatch::report(finished);
                drop(abandoned_gates);
            } else {
                executor.close(Duration::from_secs(1)).unwrap();
                assert_eq!(wake_count(&executor), 1);
            }
            assert_eq!(
                executor.submit_batch([(page_job(&memory, 0, Direction::Read), |_: JobReport| {})]),
                Err(SubmitError::Closed)
            );
            assert_eq!(executor.submit_batch(empty_jobs()), Ok(Vec::new()));
            assert_eq!(wake_count(&executor), 0);
        }
    }

    struct TempFile(std::path::PathBuf);

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn batch_file(name: &str) -> TempFile {
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        TempFile(dir.join(format!("ts-disk-batch-{}-{name}", std::process::id())))
    }

    #[derive(Default)]
    struct TwoWorkerRendezvous {
        arrivals: Mutex<usize>,
        ready: Condvar,
    }

    impl TwoWorkerRendezvous {
        fn meet(&self, timeout: Duration) -> bool {
            let mut arrivals = self.arrivals.lock();
            *arrivals += 1;
            self.ready.notify_all();
            !self
                .ready
                .wait_while_for(&mut arrivals, |count| *count < 2, timeout)
                .timed_out()
        }
    }

    #[test]
    fn submit_batch_wakes_both_parked_psync_workers() {
        const TIMEOUT: Duration = Duration::from_secs(10);
        let temp = batch_file("wake-psync");
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
        let (parked_tx, parked) = mpsc::channel();
        let woken = Arc::new(TwoWorkerRendezvous::default());
        let (done, reports) = mpsc::channel();
        let completed = Arc::new(TwoWorkerRendezvous::default());

        thread::scope(|scope| {
            // Ensure scoped workers waiting in `psync::run` wake and exit even
            // if an assertion or timeout unwinds before the explicit close below.
            struct CloseOnDrop<'a>(&'a Executor);
            impl Drop for CloseOnDrop<'_> {
                fn drop(&mut self) {
                    let _ = self.0.close(TIMEOUT);
                }
            }
            let _close = CloseOnDrop(&executor);
            let mut workers = Vec::new();
            for _ in 0..2 {
                let (shared, file, parked_tx, woken) =
                    (shared.clone(), &file, parked_tx.clone(), woken.clone());
                workers.push(scope.spawn(move || {
                    {
                        let mut queues = shared.queues.lock();
                        // Submission acquires this lock only after both workers
                        // have entered `wait_while_for`.
                        parked_tx.send(()).unwrap();
                        let wake = shared.work.wait_while_for(
                            &mut queues,
                            |q| q.drained() && !q.closing(),
                            TIMEOUT,
                        );
                        assert!(!wake.timed_out(), "submit_batch must wake both workers");
                    }
                    // A retiring I/O also broadcasts `shared.work.notify_all()`.
                    // Require both workers to meet BEFORE either enters `psync::run`
                    // so only a single broadcast from `submit_batch` can pass.
                    assert!(
                        woken.meet(TIMEOUT),
                        "both parked workers must wake from submit_batch before any I/O retires"
                    );
                    psync::run(&shared, file, ALIGNMENT);
                }));
            }
            for _ in 0..2 {
                parked.recv_timeout(TIMEOUT).expect("worker parked");
            }
            let ids = executor
                .submit_batch((0..2).map(|page| {
                    let (done, completed) = (done.clone(), completed.clone());
                    (
                        page_job(&memory, page, Direction::Read),
                        move |report: JobReport| {
                            let concurrent = report.queued.is_some() && completed.meet(TIMEOUT);
                            let _ = done.send((page, thread::current().id(), concurrent, report));
                        },
                    )
                }))
                .unwrap();
            drop(done);
            assert_eq!(ids.len(), 2);
            assert_ne!(ids[0], ids[1]);

            let mut results = [
                reports.recv_timeout(TIMEOUT).expect("first read completed"),
                reports
                    .recv_timeout(TIMEOUT)
                    .expect("second read completed"),
            ];
            results.sort_unstable_by_key(|(page, _, _, _)| *page);
            assert_ne!(results[0].1, results[1].1);
            for (expected_page, (page, _, concurrent, report)) in results.into_iter().enumerate() {
                assert_eq!(page, expected_page);
                assert!(concurrent, "both read callbacks met before either returned");
                assert_eq!(report.outcome, Ok(()));
                assert!(report.queued.is_some_and(|queued| queued <= report.elapsed));
            }
            assert_eq!(executor.pressure(), Pressure::default());
            executor.close(TIMEOUT).unwrap();
            for worker in workers {
                worker.join().unwrap();
            }
        });
    }

    #[test]
    fn submit_batch_if_evaluates_gate_and_drops_callbacks_outside_lock() {
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);
        let (dropped_tx, dropped_rx) = mpsc::channel();
        let invoked = Arc::new(AtomicBool::new(false));
        let predicate_shared = executor.shared.clone();
        let predicate_saw_unlocked = Arc::new(AtomicBool::new(false));
        let predicate_flag = predicate_saw_unlocked.clone();
        let ids = executor
            .submit_batch_if(
                (0..2).map(|page| {
                    (
                        page_job(&memory, page, Direction::Read),
                        guarded_callback(&executor, &dropped_tx, &invoked, page),
                    )
                }),
                move || {
                    predicate_flag.store(
                        predicate_shared.queues.try_lock().is_some(),
                        Ordering::SeqCst,
                    );
                    false
                },
            )
            .unwrap();
        assert!(predicate_saw_unlocked.load(Ordering::SeqCst));
        assert!(ids.is_empty());
        assert_eq!(executor.pressure(), Pressure::default());
        assert_eq!(executor.stats(), Stats::default());
        assert_eq!(wake_count(&executor), 0);
        let mut drops = [
            dropped_rx.try_recv().unwrap(),
            dropped_rx.try_recv().unwrap(),
        ];
        drops.sort_unstable_by_key(|(slot, _)| *slot);
        assert_eq!(drops, [(0, true), (1, true)]);
        assert!(!invoked.load(Ordering::Acquire));
    }

    #[test]
    fn submit_batch_if_cancels_queued_jobs_at_issue_claim_when_gate_flips() {
        for backend in [Backend::Psync, Backend::IoUring] {
            let temp = batch_file(&format!("issue-gate-{backend:?}"));
            let memory = Memory::map(2 * ALIGNMENT).unwrap();
            let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
            let executor = Executor::start(
                file,
                &[(memory.address(), memory.size())],
                ExecutorConfig {
                    backend,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();
            let live = Arc::new(AtomicBool::new(true));
            let live_gate = live.clone();
            let live_cb = live.clone();
            let (tx, rx) = mpsc::channel();
            let tx0 = tx.clone();
            let tx1 = tx;
            let ids = executor
                .submit_batch_if(
                    [
                        (
                            page_job(&memory, 0, Direction::Read),
                            Box::new(move |report: JobReport| {
                                // Flip the gate before returning from job 0's callback
                                // (for queue_depth=1, job 1 is still queued until job 0
                                // finishes and the worker claims the next chunk).
                                live_cb.store(false, Ordering::Release);
                                tx0.send((0usize, report)).unwrap();
                            }) as Box<dyn FnOnce(JobReport) + Send>,
                        ),
                        (
                            page_job(&memory, 1, Direction::Read),
                            Box::new(move |report: JobReport| {
                                tx1.send((1usize, report)).unwrap();
                            }) as Box<dyn FnOnce(JobReport) + Send>,
                        ),
                    ],
                    move || live_gate.load(Ordering::Acquire),
                )
                .unwrap();
            assert_eq!(ids.len(), 2);
            let mut reports = [
                rx.recv_timeout(Duration::from_secs(10)).unwrap(),
                rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            ];
            reports.sort_unstable_by_key(|(idx, _)| *idx);
            assert_eq!(reports[0].1.outcome, Ok(()));
            assert!(reports[0].1.queued.is_some());
            assert_eq!(reports[1].1.outcome, Err(IoError::Cancelled));
            assert_eq!(reports[1].1.queued, None);
            let stats = executor.stats();
            assert_eq!(stats.read_jobs, 1);
            assert_eq!(stats.read_bytes, ALIGNMENT as u64);
            assert_eq!(stats.cancelled_jobs, 1);
            executor.close(Duration::from_secs(10)).unwrap();
        }
    }

    fn batch_round_trip(backend: Backend) {
        let temp = batch_file(&format!("{backend:?}"));
        let mut memory = Memory::map(12 * ALIGNMENT).unwrap();
        let expected: Vec<u8> = (0..6 * ALIGNMENT)
            .map(|i| (i / ALIGNMENT * 17 + i % 251) as u8)
            .collect();
        memory.write_at(0, &expected);
        let executor = Executor::start(
            DiskFile::create(&temp.0, memory.size() as u64).unwrap(),
            &[(memory.address(), memory.size())],
            ExecutorConfig {
                backend,
                queue_depth: 2,
                write_queue_depth: 1,
                max_io_bytes: ALIGNMENT,
                write_bytes_per_second: 1 << 30,
            },
        )
        .unwrap();
        for direction in [Direction::Write, Direction::Read] {
            let (tx, rx) = mpsc::channel();
            let jobs = (0..3).map(|page| {
                let mut job = page_job(&memory, 2 * page, direction);
                job.ios[0].len = 2 * ALIGNMENT;
                if direction == Direction::Read {
                    job.ios[0].address += 6 * ALIGNMENT;
                }
                let tx = tx.clone();
                (job, move |report: JobReport| {
                    tx.send((page, report)).unwrap();
                })
            });
            let ids = executor.submit_batch(jobs).unwrap();
            assert_eq!(ids.len(), 3);
            assert!(ids.windows(2).all(|pair| pair[0] != pair[1]));
            let mut seen = [false; 3];
            for _ in 0..3 {
                let (page, report) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(report.outcome, Ok(()));
                assert!(!seen[page]);
                seen[page] = true;
            }
            assert!(seen.into_iter().all(|seen| seen));
        }
        let mut actual = vec![0; expected.len()];
        memory.read_at(6 * ALIGNMENT, &mut actual);
        assert_eq!(actual, expected);
        assert_eq!(executor.stats().read_jobs, 3);
        assert_eq!(executor.stats().write_jobs, 3);
        assert_eq!(executor.stats().read_bytes, (6 * ALIGNMENT) as u64);
        assert_eq!(executor.stats().write_bytes, (6 * ALIGNMENT) as u64);
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn submit_batch_round_trips_psync() {
        batch_round_trip(Backend::Psync);
    }

    #[test]
    fn submit_batch_round_trips_uring() {
        batch_round_trip(Backend::IoUring);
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
            .split(io, Direction::Read, 16 * ALIGNMENT)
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

    struct CloseOnDrop<'a>(&'a Executor);

    impl Drop for CloseOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.close(Duration::from_secs(5));
        }
    }

    #[test]
    fn panicking_cancellation_callback_does_not_strand_following_live_read() {
        for backend in [Backend::Psync, Backend::IoUring] {
            let scratch = batch_file(&format!("panic-cancel-{backend:?}"));
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let mem = Memory::map(2 * ALIGNMENT).unwrap();
            let executor = Executor::start(
                file,
                &[(mem.address(), mem.size())],
                ExecutorConfig {
                    backend,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();
            let _guard = CloseOnDrop(&executor);
            let gate = Arc::new(AtomicBool::new(true));
            let (first_started_tx, first_started) = mpsc::channel();
            let (release_first_tx, release_first) = mpsc::channel();
            let release_first = Mutex::new(release_first);
            // Occupy the single worker so expired job A and live job B both queue.
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: mem.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |_| {
                        first_started_tx.send(()).unwrap();
                        let _ = release_first.lock().recv();
                    },
                )
                .unwrap();
            first_started.recv_timeout(Duration::from_secs(5)).unwrap();

            // Queue gated job A whose cancellation callback panics once the gate flips.
            let g = gate.clone();
            let (cancel_tx, cancel_rx) = mpsc::channel();
            let ids = executor
                .submit_batch_if(
                    [(
                        Job {
                            direction: Direction::Read,
                            ios: vec![Io {
                                file_offset: 0,
                                address: mem.address(),
                                len: ALIGNMENT,
                            }],
                        },
                        move |report: JobReport| {
                            cancel_tx.send(report.outcome).unwrap();
                            panic!("injected cancellation callback panic");
                        },
                    )],
                    move || g.load(Ordering::Acquire),
                )
                .unwrap();
            assert_eq!(ids.len(), 1);
            // Queue live job B immediately behind A.
            let (live_tx, live_rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: ALIGNMENT as u64,
                            address: mem.address() + ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| live_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            // Flip A's gate closed before releasing the worker so next_or_cancel
            // retires A (panicking callback) and claims B in the same iteration.
            gate.store(false, Ordering::Release);
            release_first_tx.send(()).unwrap();

            assert_eq!(
                cancel_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Err(IoError::Cancelled)
            );
            assert_eq!(
                live_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Ok(())
            );
            let pressure = executor.pressure();
            assert_eq!(pressure.jobs, 0);
            assert_eq!(pressure.inflight_bytes, 0);
        }
    }

    #[test]
    fn gate_drop_reentering_executor_and_panicking_gate_do_not_deadlock_or_strand() {
        let scratch = batch_file("gate-drop-and-panic");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let mem = Memory::map(ALIGNMENT).unwrap();
        let executor = Arc::new(
            Executor::start(
                file,
                &[(mem.address(), mem.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );

        // 1. Gate capture's Drop calls `executor.stats()` when the final Arc drops.
        struct StatsOnDrop {
            exec: std::sync::Weak<Executor>,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for StatsOnDrop {
            fn drop(&mut self) {
                if let Some(exec) = self.exec.upgrade() {
                    let _ = exec.stats();
                }
                self.dropped.store(true, Ordering::Release);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = StatsOnDrop {
            exec: Arc::downgrade(&executor),
            dropped: dropped.clone(),
        };
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .submit_batch_if(
                [(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: mem.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report: JobReport| done_tx.send(report.outcome).unwrap(),
                )],
                move || {
                    let _ = &guard;
                    true
                },
            )
            .unwrap();
        assert_eq!(
            done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Ok(())
        );
        // Poll briefly for report() to drop the gate right after done().
        let deadline = Instant::now() + Duration::from_secs(5);
        while !dropped.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "gate destructor did not run");
            std::thread::yield_now();
        }

        // 2. Gate predicate that panics on issue claim cancels its job without
        //    stranding the executor or blocking a subsequent live read.
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = calls.clone();
        let (panic_job_tx, panic_job_rx) = mpsc::channel();
        executor
            .submit_batch_if(
                [(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: mem.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report: JobReport| panic_job_tx.send(report.outcome).unwrap(),
                )],
                move || {
                    if c.fetch_add(1, Ordering::AcqRel) == 0 {
                        true // pass admission
                    } else {
                        panic!("injected gate panic at claim time");
                    }
                },
            )
            .unwrap();
        assert_eq!(
            panic_job_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(IoError::Cancelled)
        );
        let (ok_tx, ok_rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: mem.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |report| ok_tx.send(report.outcome).unwrap(),
            )
            .unwrap();
        assert_eq!(ok_rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        assert_eq!(executor.pressure().jobs, 0);
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn expired_gated_write_does_not_spend_pacer_budget_for_live_write() {
        // Case 1: Backlog cancel on 2nd gate evaluation (pacer never debits burst).
        {
            let scratch = batch_file("gated-write-pacer-backlog");
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let mem = Memory::map(2 * ALIGNMENT).unwrap();
            // Burst is 4 KiB and refill rate is 1 B/s: spending burst on the
            // expired write would stall the live write for ~4,096 seconds.
            let executor = Executor::start(
                file,
                &[(mem.address(), mem.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1,
                },
            )
            .unwrap();
            let _guard = CloseOnDrop(&executor);
            let (expired_tx, expired_rx) = mpsc::channel();
            let (live_tx, live_rx) = mpsc::channel();
            let evals = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let e = evals.clone();
            executor
                .submit_batch_if(
                    [(
                        Job {
                            direction: Direction::Write,
                            ios: vec![Io {
                                file_offset: 0,
                                address: mem.address(),
                                len: ALIGNMENT,
                            }],
                        },
                        move |report: JobReport| expired_tx.send(report.outcome).unwrap(),
                    )],
                    // Deterministic: pass admission (eval 0), expire at pacer backlog check (eval 1).
                    move || e.fetch_add(1, Ordering::AcqRel) == 0,
                )
                .unwrap();
            assert_eq!(
                expired_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Err(IoError::Cancelled)
            );
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: ALIGNMENT as u64,
                            address: mem.address() + ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| live_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            assert_eq!(
                live_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Ok(())
            );
        }

        // Case 2: Post-pace refund on 3rd gate evaluation (pacer debits burst
        // and moves write into `writes`; worker cancels it and refunds burst).
        {
            let scratch = batch_file("gated-write-pacer-refund");
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let mem = Memory::map(2 * ALIGNMENT).unwrap();
            let executor = Executor::start(
                file,
                &[(mem.address(), mem.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1,
                },
            )
            .unwrap();
            let _guard = CloseOnDrop(&executor);
            let (worker_busy_tx, worker_busy) = mpsc::channel();
            let (release_worker_tx, release_worker) = mpsc::channel();
            let release_worker = Mutex::new(release_worker);
            // Hold the single worker so the pacer can debit and move the write into `writes`.
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: mem.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |_| {
                        worker_busy_tx.send(()).unwrap();
                        let _ = release_worker.lock().recv();
                    },
                )
                .unwrap();
            worker_busy.recv_timeout(Duration::from_secs(5)).unwrap();

            let (paced_tx, paced_rx) = mpsc::channel();
            let (expired_tx, expired_rx) = mpsc::channel();
            let (live_tx, live_rx) = mpsc::channel();
            let evals = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let e = evals.clone();
            executor
                .submit_batch_if(
                    [(
                        Job {
                            direction: Direction::Write,
                            ios: vec![Io {
                                file_offset: 0,
                                address: mem.address(),
                                len: ALIGNMENT,
                            }],
                        },
                        move |report: JobReport| expired_tx.send(report.outcome).unwrap(),
                    )],
                    // Deterministic: pass admission (0) and pacer backlog check (1),
                    // then expire when the worker claims from `writes` (2).
                    move || {
                        let call = e.fetch_add(1, Ordering::AcqRel);
                        if call == 1 {
                            let _ = paced_tx.send(());
                        }
                        call < 2
                    },
                )
                .unwrap();
            paced_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // Wait until the pacer has moved the chunk from backlog into `writes`
            // without re-evaluating the gate.
            let deadline = Instant::now() + Duration::from_secs(5);
            while executor.shared.queues.lock().writes_len() == 0 {
                assert!(Instant::now() < deadline, "pacer did not release write");
                thread::yield_now();
            }
            release_worker_tx.send(()).unwrap();
            assert_eq!(
                expired_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Err(IoError::Cancelled)
            );
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: ALIGNMENT as u64,
                            address: mem.address() + ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| live_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            assert_eq!(
                live_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Ok(())
            );
        }
    }

    #[test]
    fn psync_close_with_paced_write_in_writes_does_not_livelock() {
        let scratch = batch_file("psync-close-paced-write");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let mem = Memory::map(2 * ALIGNMENT).unwrap();
        let executor = Arc::new(
            Executor::start(
                file,
                &[(mem.address(), mem.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (worker_busy_tx, worker_busy) = mpsc::channel();
        let (release_worker_tx, release_worker) = mpsc::channel();
        let release_worker = Mutex::new(release_worker);
        struct ReleaseOnDrop(Option<mpsc::Sender<()>>);
        impl ReleaseOnDrop {
            fn release(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.release();
            }
        }
        let mut release_guard = ReleaseOnDrop(Some(release_worker_tx));
        // Park the single psync worker until explicitly released (or test
        // unwind drops the sender) so an ungated write sits in `writes`.
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: 0,
                        address: mem.address(),
                        len: ALIGNMENT,
                    }],
                },
                move |_| {
                    worker_busy_tx.send(()).unwrap();
                    let _ = release_worker.lock().recv();
                },
            )
            .unwrap();
        worker_busy.recv_timeout(Duration::from_secs(5)).unwrap();

        let (write_tx, write_rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: ALIGNMENT as u64,
                        address: mem.address() + ALIGNMENT,
                        len: ALIGNMENT,
                    }],
                },
                move |report| write_tx.send(report.outcome).unwrap(),
            )
            .unwrap();
        // Wait until the pacer has moved the write from backlog into `writes`.
        let deadline = Instant::now() + Duration::from_secs(5);
        while executor.shared.queues.lock().writes_len() == 0 {
            assert!(Instant::now() < deadline, "pacer did not release write");
            thread::yield_now();
        }
        // Start close() while the worker is still parked so Queues::close()
        // deterministically cancels the write directly out of `writes`, then
        // release the worker and verify close() returns Ok(()) without livelock.
        let closer = executor.clone();
        let close_thread = thread::spawn(move || closer.close(Duration::from_secs(5)));
        assert_eq!(
            write_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Err(IoError::Cancelled)
        );
        release_guard.release();
        assert!(close_thread.join().unwrap().is_ok());
    }

    #[test]
    fn close_with_reentrant_gate_drop_does_not_deadlock() {
        let memory = Memory::map(ALIGNMENT).unwrap();
        let executor = Arc::new(idle_executor(&memory));
        struct ReentrantCloseGate {
            exec: std::sync::Weak<Executor>,
            inner: Arc<Mutex<Option<Result<(), CloseError>>>>,
        }
        impl Drop for ReentrantCloseGate {
            fn drop(&mut self) {
                if let Some(exec) = self.exec.upgrade() {
                    *self.inner.lock() = Some(exec.close(Duration::ZERO));
                }
            }
        }
        let inner = Arc::new(Mutex::new(None));
        let guard = ReentrantCloseGate {
            exec: Arc::downgrade(&executor),
            inner: inner.clone(),
        };
        let (done_tx, done_rx) = mpsc::channel();
        executor
            .submit_batch_if(
                [(
                    page_job(&memory, 0, Direction::Read),
                    move |report: JobReport| done_tx.send(report.outcome).unwrap(),
                )],
                move || {
                    let _ = &guard;
                    true
                },
            )
            .unwrap();
        assert!(executor.close(Duration::from_secs(5)).is_ok());
        assert_eq!(done_rx.try_recv().unwrap(), Err(IoError::Cancelled));
        assert!(matches!(*inner.lock(), Some(Err(CloseError))));
    }

    #[test]
    fn custom_panic_payload_in_gate_and_callback_is_dropped_outside_lock() {
        struct TrackedPayload {
            shared: Arc<Shared>,
            dropped: Arc<AtomicBool>,
            unlocked: Arc<AtomicBool>,
        }
        impl Drop for TrackedPayload {
            fn drop(&mut self) {
                self.unlocked
                    .store(self.shared.queues.try_lock().is_some(), Ordering::Release);
                self.dropped.store(true, Ordering::Release);
            }
        }

        let memory = Memory::map(ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);

        // 1. Custom panic payload thrown by gate at admission is dropped outside lock.
        let admission_dropped = Arc::new(AtomicBool::new(false));
        let admission_unlocked = Arc::new(AtomicBool::new(false));
        let flag = admission_dropped.clone();
        let unlocked = admission_unlocked.clone();
        let shared = executor.shared.clone();
        let ids = executor
            .submit_batch_if(
                [(page_job(&memory, 0, Direction::Read), |_: JobReport| {})],
                move || {
                    std::panic::panic_any(TrackedPayload {
                        shared: shared.clone(),
                        dropped: flag.clone(),
                        unlocked: unlocked.clone(),
                    })
                },
            )
            .unwrap();
        assert!(ids.is_empty());
        assert!(admission_dropped.load(Ordering::Acquire));
        assert!(admission_unlocked.load(Ordering::Acquire));

        // 2. Custom panic payload thrown by cancellation callback is dropped outside lock.
        let callback_dropped = Arc::new(AtomicBool::new(false));
        let callback_unlocked = Arc::new(AtomicBool::new(false));
        let cb_flag = callback_dropped.clone();
        let cb_unlocked = callback_unlocked.clone();
        let cb_shared = executor.shared.clone();
        executor
            .submit(page_job(&memory, 0, Direction::Read), move |_| {
                std::panic::panic_any(TrackedPayload {
                    shared: cb_shared,
                    dropped: cb_flag,
                    unlocked: cb_unlocked,
                });
            })
            .unwrap();
        assert!(executor.close(Duration::from_secs(5)).is_ok());
        assert!(callback_dropped.load(Ordering::Acquire));
        assert!(callback_unlocked.load(Ordering::Acquire));
    }

    #[test]
    fn worker_reentrant_close_during_outer_close_wait_does_not_deadlock() {
        struct CloseOnDrop {
            executor: Arc<Executor>,
            result: Arc<Mutex<Option<Result<(), CloseError>>>>,
        }
        impl Drop for CloseOnDrop {
            fn drop(&mut self) {
                *self.result.lock() = Some(self.executor.close(Duration::from_secs(5)));
            }
        }

        let temp = batch_file("worker-reentrant-close");
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
        let executor = Arc::new(
            Executor::start(
                file,
                &[(memory.address(), memory.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (in_cb_tx, in_cb_rx) = mpsc::channel();
        let (entered_wait_tx, entered_wait_rx) = mpsc::channel();
        let inner_result = Arc::new(Mutex::new(None));
        let guard = CloseOnDrop {
            executor: executor.clone(),
            result: inner_result.clone(),
        };
        executor.lifecycle.lock().on_exit_wait = Some(Box::new(move || {
            entered_wait_tx.send(()).unwrap();
        }));
        let ids = executor
            .submit_batch_if(
                [(
                    page_job(&memory, 0, Direction::Read),
                    move |report: JobReport| {
                        in_cb_tx.send(report.outcome).unwrap();
                        // Wait until outer close() has finished reporting and
                        // reached the exact worker-exit wait boundary.
                        entered_wait_rx
                            .recv_timeout(Duration::from_secs(5))
                            .unwrap();
                    },
                )],
                move || {
                    let _ = &guard;
                    true
                },
            )
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(
            in_cb_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            Ok(())
        );

        // Outer close must not deadlock when the live worker drops the gate
        // and calls close() while outer close is at the worker-exit wait.
        assert!(executor.close(Duration::from_secs(5)).is_ok());
        assert!(matches!(*inner_result.lock(), Some(Err(CloseError))));
    }

    #[test]
    fn submit_batch_if_moves_gate_to_admitted_jobs_without_unwinding_submitter() {
        struct PanicOnDrop {
            dropped: Arc<AtomicBool>,
        }
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
                panic!("gate destructor panicked after admission");
            }
        }

        // Verify ownership transfer: when a batch of 2 jobs is admitted and
        // still queued, only the 2 admitted jobs hold clones of the gate.
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let executor = idle_executor(&memory);
        let token = Arc::new(());
        let weak = Arc::downgrade(&token);
        let ids = executor
            .submit_batch_if(
                (0..2).map(|page| (page_job(&memory, page, Direction::Read), |_: JobReport| {})),
                move || {
                    let _ = &token;
                    true
                },
            )
            .unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(weak.strong_count(), 1);
        executor.cancel(ids[0]);
        assert_eq!(weak.strong_count(), 1);
        executor.cancel(ids[1]);
        assert_eq!(weak.strong_count(), 0);

        // End-to-end: a gate whose Drop panics does not unwind submit_batch_if
        // even when a live worker completes immediately.
        let temp = batch_file("gate-drop-no-unwind-submitter");
        let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
        let live = Executor::start(
            file,
            &[(memory.address(), memory.size())],
            ExecutorConfig {
                backend: Backend::Psync,
                queue_depth: 1,
                write_queue_depth: 1,
                max_io_bytes: ALIGNMENT,
                write_bytes_per_second: 1 << 30,
            },
        )
        .unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = PanicOnDrop {
            dropped: dropped.clone(),
        };
        let (tx, rx) = mpsc::channel();
        let ids = live
            .submit_batch_if(
                [(
                    page_job(&memory, 0, Direction::Read),
                    move |report: JobReport| {
                        tx.send(report.outcome).unwrap();
                    },
                )],
                move || {
                    let _ = &guard;
                    true
                },
            )
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
        assert!(live.close(Duration::from_secs(5)).is_ok());
        assert!(dropped.load(Ordering::Acquire));

        // Rejected batches (validation error, false predicate, empty batch,
        // closed executor) must also isolate panics thrown by an unadmitted
        // gate's destructor.
        let invalid_dropped = Arc::new(AtomicBool::new(false));
        let invalid_guard = PanicOnDrop {
            dropped: invalid_dropped.clone(),
        };
        assert_eq!(
            executor.submit_batch_if(
                [(
                    Job {
                        direction: Direction::Read,
                        ios: Vec::new(),
                    },
                    |_: JobReport| {},
                )],
                move || {
                    let _ = &invalid_guard;
                    true
                },
            ),
            Err(SubmitError::Empty)
        );
        assert!(invalid_dropped.load(Ordering::Acquire));

        let rejected_dropped = Arc::new(AtomicBool::new(false));
        let rejected_guard = PanicOnDrop {
            dropped: rejected_dropped.clone(),
        };
        let rejected_ids = executor
            .submit_batch_if(
                [(page_job(&memory, 0, Direction::Read), |_: JobReport| {})],
                move || {
                    let _ = &rejected_guard;
                    false
                },
            )
            .unwrap();
        assert!(rejected_ids.is_empty());
        assert!(rejected_dropped.load(Ordering::Acquire));

        let empty_dropped = Arc::new(AtomicBool::new(false));
        let empty_guard = PanicOnDrop {
            dropped: empty_dropped.clone(),
        };
        let empty_ids = executor
            .submit_batch_if(std::iter::empty::<(Job, fn(JobReport))>(), move || {
                let _ = &empty_guard;
                true
            })
            .unwrap();
        assert!(empty_ids.is_empty());
        assert!(empty_dropped.load(Ordering::Acquire));

        assert!(executor.close(Duration::from_secs(5)).is_ok());
        let closed_dropped = Arc::new(AtomicBool::new(false));
        let closed_guard = PanicOnDrop {
            dropped: closed_dropped.clone(),
        };
        assert_eq!(
            executor.submit_batch_if(
                [(page_job(&memory, 0, Direction::Read), |_: JobReport| {})],
                move || {
                    let _ = &closed_guard;
                    true
                },
            ),
            Err(SubmitError::Closed)
        );
        assert!(closed_dropped.load(Ordering::Acquire));
    }

    #[test]
    fn worker_gate_drop_calling_first_close_returns_error_and_leaves_external_close_intact() {
        type WorkerCloseOutcome = (Result<(), CloseError>, Duration);
        struct CloseOnDrop {
            executor: Arc<Executor>,
            result: Arc<Mutex<Option<WorkerCloseOutcome>>>,
            done_tx: mpsc::Sender<()>,
        }
        impl Drop for CloseOnDrop {
            fn drop(&mut self) {
                let start = Instant::now();
                let res = self.executor.close(Duration::from_secs(5));
                *self.result.lock() = Some((res, start.elapsed()));
                let _ = self.done_tx.send(());
            }
        }

        for backend in [Backend::Psync, Backend::IoUring] {
            let temp = batch_file(&format!("worker-first-close-{backend:?}"));
            let memory = Memory::map(ALIGNMENT).unwrap();
            let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
            let executor = Arc::new(
                Executor::start(
                    file,
                    &[(memory.address(), memory.size())],
                    ExecutorConfig {
                        backend,
                        queue_depth: 1,
                        write_queue_depth: 1,
                        max_io_bytes: ALIGNMENT,
                        write_bytes_per_second: 1 << 30,
                    },
                )
                .unwrap(),
            );
            let (drop_tx, drop_rx) = mpsc::channel();
            let (read_tx, read_rx) = mpsc::channel();
            let worker_result = Arc::new(Mutex::new(None));
            let guard = CloseOnDrop {
                executor: executor.clone(),
                result: worker_result.clone(),
                done_tx: drop_tx,
            };
            let ids = executor
                .submit_batch_if(
                    [(
                        page_job(&memory, 0, Direction::Read),
                        move |report: JobReport| {
                            read_tx.send(report.outcome).unwrap();
                        },
                    )],
                    move || {
                        let _ = &guard;
                        true
                    },
                )
                .unwrap();
            assert_eq!(ids.len(), 1);
            assert_eq!(
                read_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                Ok(())
            );
            // The worker retires the job, drops the gate, and calls close()
            // FIRST; it must fail immediately without waiting on its own exit.
            drop_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let (res, elapsed) = worker_result.lock().take().unwrap();
            assert!(matches!(res, Err(CloseError)));
            assert!(
                elapsed < Duration::from_secs(1),
                "worker-initiated close must not wait for timeout: {elapsed:?}"
            );
            // External close must still own shutdown and succeed cleanly.
            assert!(executor.close(Duration::from_secs(5)).is_ok());
        }
    }

    #[test]
    fn dropping_last_executor_arc_on_worker_closes_queues_and_exits_threads() {
        for backend in [Backend::Psync, Backend::IoUring] {
            let temp = batch_file(&format!("worker-last-arc-drop-{backend:?}"));
            let memory = Memory::map(2 * ALIGNMENT).unwrap();
            let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
            let executor = Arc::new(
                Executor::start(
                    file,
                    &[(memory.address(), memory.size())],
                    ExecutorConfig {
                        backend,
                        queue_depth: 1,
                        write_queue_depth: 1,
                        max_io_bytes: ALIGNMENT,
                        write_bytes_per_second: 1 << 30,
                    },
                )
                .unwrap(),
            );
            let weak_shared = Arc::downgrade(&executor.shared);
            let (in_cb_tx, in_cb_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let (queued_tx, queued_rx) = mpsc::channel();
            let gate_executor = executor.clone();
            let ids = executor
                .submit_batch_if(
                    [(
                        page_job(&memory, 0, Direction::Read),
                        move |report: JobReport| {
                            in_cb_tx.send(report.outcome).unwrap();
                            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                        },
                    )],
                    move || {
                        let _ = &gate_executor;
                        true
                    },
                )
                .unwrap();
            assert_eq!(ids.len(), 1);
            assert_eq!(
                in_cb_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Ok(())
            );

            // Queue a second job while the single worker is busy in job 1's callback.
            executor
                .submit(
                    page_job(&memory, 1, Direction::Read),
                    move |report: JobReport| {
                        queued_tx.send(report.outcome).unwrap();
                    },
                )
                .unwrap();

            // Drop the only external Arc<Executor> before releasing the worker
            // so the gate's Drop on the worker runs `Executor::drop`.
            drop(executor);
            release_tx.send(()).unwrap();

            assert_eq!(
                queued_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Err(IoError::Cancelled)
            );
            // Every worker and the pacer must observe closing() and exit,
            // releasing the last Arc<Shared>.
            let deadline = Instant::now() + Duration::from_secs(5);
            while weak_shared.upgrade().is_some() {
                assert!(
                    Instant::now() < deadline,
                    "{backend:?} workers did not exit after worker-side Executor::drop"
                );
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    #[test]
    fn fatal_breakdown_detaches_abandoned_gates_holding_executor_arc() {
        let memory = Memory::map(ALIGNMENT).unwrap();
        let executor = Arc::new(idle_executor(&memory));
        let weak_shared = Arc::downgrade(&executor.shared);
        let (abandoned_tx, abandoned_rx) = mpsc::channel::<Result<(), IoError>>();
        let gate_executor = executor.clone();
        let ids = executor
            .submit_batch_if(
                [(
                    page_job(&memory, 0, Direction::Read),
                    move |report: JobReport| {
                        let _ = abandoned_tx.send(report.outcome);
                    },
                )],
                move || {
                    let _ = &gate_executor;
                    true
                },
            )
            .unwrap();
        assert_eq!(ids.len(), 1);
        // Move the single chunk into flight (as io_uring does before a fatal
        // submit_and_wait error) so break_down leaves the JobEntry abandoned.
        let claimed = executor
            .shared
            .claim_nonblocking(executor.shared.limits)
            .unwrap();
        assert_eq!(claimed.job, ids[0].0);

        let (finished, abandoned_gates) = executor.shared.queues.lock().break_down();
        assert!(finished.is_empty());
        assert_eq!(abandoned_gates.len(), 1);
        dispatch::report(finished);
        drop(abandoned_gates);

        // Once the external Arc<Executor> drops, detaching the gate must break
        // the Executor -> Shared -> Queues -> JobEntry -> IssueGate cycle so
        // Shared drops and the abandoned callback's sender disconnects.
        drop(executor);
        assert!(weak_shared.upgrade().is_none());
        assert_eq!(
            abandoned_rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        );
    }

    #[test]
    fn close_with_duration_max_succeeds_without_panicking_or_losing_ownership() {
        for backend in [Backend::Psync, Backend::IoUring] {
            let temp = batch_file(&format!("close-duration-max-{backend:?}"));
            let memory = Memory::map(ALIGNMENT).unwrap();
            let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
            let executor = Executor::start(
                file,
                &[(memory.address(), memory.size())],
                ExecutorConfig {
                    backend,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();
            assert!(executor.close(Duration::MAX).is_ok());
            assert!(executor.close(Duration::ZERO).is_ok());
        }
    }

    #[test]
    fn gate_evaluating_executor_stats_and_panicking_does_not_deadlock() {
        for backend in [Backend::Psync, Backend::IoUring] {
            let temp = batch_file(&format!("gate-reentrant-stats-{backend:?}"));
            let memory = Memory::map(ALIGNMENT).unwrap();
            let file = DiskFile::create(&temp.0, memory.size() as u64).unwrap();
            let executor = Arc::new(
                Executor::start(
                    file,
                    &[(memory.address(), memory.size())],
                    ExecutorConfig {
                        backend,
                        queue_depth: 1,
                        write_queue_depth: 1,
                        max_io_bytes: ALIGNMENT,
                        write_bytes_per_second: 1 << 30,
                    },
                )
                .unwrap(),
            );
            let gate_exec = Arc::downgrade(&executor);
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (tx, rx) = mpsc::channel();
            let ids = executor
                .submit_batch_if(
                    [(
                        page_job(&memory, 0, Direction::Read),
                        move |report: JobReport| tx.send(report.outcome).unwrap(),
                    )],
                    move || {
                        // Re-entering Executor::stats() on both admission (call 0)
                        // and worker claim (call 1, which then panics) must never
                        // deadlock on Shared::queues.
                        if let Some(exec) = gate_exec.upgrade() {
                            let _ = exec.stats();
                        }
                        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            true
                        } else {
                            panic!("reentrant claim gate panic");
                        }
                    },
                )
                .unwrap();
            assert_eq!(ids.len(), 1);
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(5)).unwrap(),
                Err(IoError::Cancelled)
            );
            assert!(executor.close(Duration::from_secs(5)).is_ok());
        }
    }
}
