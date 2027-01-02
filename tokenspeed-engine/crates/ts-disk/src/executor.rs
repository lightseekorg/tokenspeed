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
    collections::BTreeMap,
    io,
    os::fd::{FromRawFd, OwnedFd},
    sync::{atomic::Ordering, Arc},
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
// Default read request split cap (1 MiB) so single-stream reads keep multiple
// NVMe flash dies active while writes coalesce up to `config.max_io_bytes`.
const DEFAULT_READ_MAX_IO_BYTES: usize = 1 << 20;

/// How jobs reach the device. Chosen explicitly: io_uring needs a kernel and
/// a seccomp policy that allow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// io_uring with per-piece fixed buffers where supported.
    IoUring,
    /// A pool of threads calling `pread`/`pwrite`.
    Psync,
}

/// How the ring registered its buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RegistrationMode {
    /// At least one piece was registered directly as an `io_uring` fixed
    /// buffer (including mixed setups where ordinary pieces are fixed while
    /// HugeTLB or unverified pieces use unregistered `O_DIRECT`; startup logs
    /// report `skipped_fixed` for mixed tables).
    Fixed,
    /// A separate anonymous mapping was registered to stage requests.
    BounceFixed,
    /// No fixed buffers (psync or ordinary O_DIRECT).
    #[default]
    Unregistered,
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
    /// Fixed buffer registration selected at startup.
    pub uring_registration_mode: RegistrationMode,
    /// Bytes actually copied to or from a bounce buffer.
    pub actual_bounce_io_bytes_total: u64,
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
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The registered memory, cut into fixed-buffer pieces, by address.
#[derive(Debug, Clone)]
pub(crate) struct Pieces {
    /// (start, end) of each piece, sorted and disjoint.
    pieces: Vec<(usize, usize)>,
    /// Optional per-piece flag marking pieces that bypass `io_uring`
    /// fixed-buffer registration (HugeTLB or unverified backing) when the
    /// caller already inspected its regions, avoiding a second
    /// `/proc/self/maps` / `/proc/self/smaps` scan.
    skip_fixed: Option<Vec<bool>>,
}

impl Pieces {
    pub(crate) fn new(memory: &[(usize, usize)]) -> Result<Self, StartError> {
        let tagged: Vec<(usize, usize, bool)> = memory
            .iter()
            .map(|&(address, size)| (address, size, false))
            .collect();
        let mut pieces = Self::new_with_skip_fixed(&tagged)?;
        pieces.skip_fixed = None;
        Ok(pieces)
    }

    pub(crate) fn new_with_skip_fixed(memory: &[(usize, usize, bool)]) -> Result<Self, StartError> {
        if memory.is_empty() {
            return Err(StartError::Memory("at least one region is required"));
        }
        let mut regions = memory.to_vec();
        regions.sort_unstable_by_key(|&(address, size, _)| (address, size));
        let mut pieces = Vec::new();
        let mut skip_fixed = Vec::new();
        let mut previous_end = 0;
        for (address, size, bypass_fixed) in regions {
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
                skip_fixed.push(bypass_fixed);
                start = piece_end;
            }
        }
        Ok(Self {
            pieces,
            skip_fixed: Some(skip_fixed),
        })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pieces.iter().copied()
    }

    pub(crate) fn skip_fixed_flags(&self) -> Option<&[bool]> {
        self.skip_fixed.as_deref()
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

    /// Append requests of at most `max_io_bytes` that each stay in one piece,
    /// coalescing contiguous `(file_offset, address)` spans across consecutive
    /// whole `Io`s in the same piece; returns `None` when part of `io` is
    /// outside registered memory.
    pub(crate) fn split_into(
        &self,
        io: Io,
        io_index: usize,
        direction: Direction,
        max_io_bytes: usize,
        chunks: &mut Vec<Chunk>,
        coalesced_spans: &mut BTreeMap<usize, usize>,
    ) -> Option<()> {
        let (first_piece_idx, first_end) = self.find(io.address)?;
        let first_piece = u16::try_from(first_piece_idx).expect("pieces fit u16");
        // Coalesce `io` into `prev` only when both `prev` and `io` are whole
        // `Io` rows in the same registered piece and fit within `max_io_bytes`.
        // This keeps every coalesced chunk aligned to exact `Job::ios` row
        // boundaries so a failed coalesced read can split back per row.
        let prev_is_whole = chunks.len() < 2
            || chunks[chunks.len() - 2].io_index != chunks[chunks.len() - 1].io_index;
        if prev_is_whole && io.len <= first_end - io.address {
            if let Some(prev) = chunks.last_mut() {
                let prev_count = coalesced_spans.get(&prev.io_index).copied().unwrap_or(1);
                if prev.io_index + prev_count == io_index
                    && prev.piece == first_piece
                    && io.len <= max_io_bytes - prev.len
                    && prev.file_offset + prev.len as u64 == io.file_offset
                    && prev.address + prev.len == io.address
                {
                    prev.len += io.len;
                    coalesced_spans.insert(prev.io_index, prev_count + 1);
                    return Some(());
                }
            }
        }
        let (mut file_offset, mut address, mut remaining) = (io.file_offset, io.address, io.len);
        while remaining > 0 {
            let (index, end) = self.find(address)?;
            let piece = u16::try_from(index).expect("pieces fit u16");
            let len = remaining.min(end - address).min(max_io_bytes);
            chunks.push(Chunk {
                job: 0,
                io_index,
                direction,
                file_offset,
                address,
                len,
                piece,
            });
            file_offset += len as u64;
            address += len;
            remaining -= len;
        }
        Some(())
    }

    /// Cut `io` into requests of at most `max_io_bytes` that each stay in
    /// one piece; None when part of it is not registered.
    #[cfg(test)]
    pub(crate) fn split(
        &self,
        io: Io,
        io_index: usize,
        direction: Direction,
        max_io_bytes: usize,
    ) -> Option<Vec<Chunk>> {
        let mut chunks = Vec::new();
        let mut spans = BTreeMap::new();
        self.split_into(
            io,
            io_index,
            direction,
            max_io_bytes,
            &mut chunks,
            &mut spans,
        )?;
        Some(chunks)
    }
}

/// Runs disk jobs on one file and the memory it was started with.
pub struct Executor {
    shared: Arc<Shared>,
    pieces: Pieces,
    file_size: u64,
    read_max_io_bytes: usize,
    write_max_io_bytes: usize,
    registration_mode: RegistrationMode,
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
}

#[cfg(test)]
thread_local! {
    static FAIL_SPAWN_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_fail_spawn_name(name: Option<String>) {
    FAIL_SPAWN_NAME.with(|target| *target.borrow_mut() = name);
}

#[cfg(test)]
pub(crate) fn check_fail_spawn(name: &str) -> io::Result<()> {
    if FAIL_SPAWN_NAME.with(|target| target.borrow().as_deref() == Some(name)) {
        return Err(io::Error::from_raw_os_error(libc::EAGAIN));
    }
    Ok(())
}

#[derive(Default, PartialEq, Eq)]
enum Shutdown {
    #[default]
    Open,
    Closing,
    Closed,
    ReaperFailed,
}

/// Validate `(address, size)` regions with the same alignment, overflow,
/// overlap, and piece-count rules as [`Executor::start`], cut them into
/// executor pieces (at most 1 GiB each), and classify each piece's
/// `VM_HUGETLB` overlap (pre-filtering via `/proc/self/maps` and falling back
/// to a single `/proc/self/smaps` scan only when a file-backed VMA overlaps).
///
/// Unverified pieces (when `/proc/self/smaps` cannot be opened or read) are
/// returned as [`crate::HugeTlbKind::Unknown`] so callers can keep ring
/// allocations on ordinary pages while still bypassing `io_uring` fixed-buffer
/// registration via [`crate::HugeTlbKind::skip_fixed_registration`].
pub fn classify_hugetlb_pieces(
    memory: &[(usize, usize)],
) -> Result<Vec<(usize, usize, crate::memory::HugeTlbKind)>, StartError> {
    classify_hugetlb_pieces_with(memory, crate::memory::hugetlb_range_kinds)
}

fn classify_hugetlb_pieces_with(
    memory: &[(usize, usize)],
    classify: impl FnOnce(&[(usize, usize)]) -> Vec<crate::memory::HugeTlbKind>,
) -> Result<Vec<(usize, usize, crate::memory::HugeTlbKind)>, StartError> {
    let pieces = Pieces::new(memory)?;
    let ranges: Vec<(usize, usize)> = pieces
        .iter()
        .map(|(start, end)| (start, end - start))
        .collect();
    let kinds = classify(&ranges);
    assert_eq!(kinds.len(), ranges.len());
    Ok(ranges
        .into_iter()
        .zip(kinds)
        .map(|((start, len), kind)| (start, len, kind))
        .collect())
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
        Self::start_with_pieces(file, Pieces::new(memory)?, config)
    }

    /// Like [`Executor::start`], but accepts pre-classified `(address, size,
    /// skip_fixed)` tuples so callers that already inspected their backing
    /// regions (for example, via [`crate::classify_hugetlb_pieces`] and
    /// [`crate::HugeTlbKind::skip_fixed_registration`], plus
    /// [`crate::Memory::is_hugetlb`]) avoid a redundant `/proc/self/maps` /
    /// `/proc/self/smaps` scan on `io_uring` startup.
    ///
    /// Each tuple's boolean flag is replicated across every 1 GiB piece split
    /// from that tuple, so regions larger than 1 GiB that may mix HugeTLB and
    /// ordinary VMAs should be pre-split with [`crate::classify_hugetlb_pieces`].
    pub fn start_with_skip_fixed_flags(
        file: DiskFile,
        memory: &[(usize, usize, bool)],
        config: ExecutorConfig,
    ) -> Result<Self, StartError> {
        Self::start_with_pieces(file, Pieces::new_with_skip_fixed(memory)?, config)
    }

    fn start_with_pieces(
        file: DiskFile,
        pieces: Pieces,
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
        let read_max_io_bytes = resolve_read_max_io_bytes(config.max_io_bytes)?;
        let bounce_workers = match config.backend {
            Backend::IoUring => crate::bounce::worker_count()?,
            Backend::Psync => 0,
        };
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
        let mut executor = Self::with_split_limits(
            Arc::new(Shared::new(limits, eventfd)),
            pieces,
            file.size(),
            read_max_io_bytes,
            config.max_io_bytes,
        );
        // Spawn the pacer first so thread exhaustion fails before registering
        // fixed buffers. On any failure below, zero jobs have been submitted,
        // so join already-spawned threads directly instead of spawning a reaper.
        let started = (|| -> Result<RegistrationMode, StartError> {
            let rate = config.write_bytes_per_second;
            let max_io_bytes = config.max_io_bytes;
            executor.spawn("ts-disk-pacer".to_owned(), move |shared| {
                dispatch::pace(shared, rate, max_io_bytes);
            })?;
            match config.backend {
                Backend::IoUring => {
                    let mut ring = uring::Ring::new_with_workers(
                        &file,
                        &executor.pieces,
                        config.queue_depth,
                        config.max_io_bytes,
                        bounce_workers,
                    )
                    .map_err(StartError::Ring)?;
                    ring.ensure_copy_pool(&executor.shared)
                        .map_err(StartError::Thread)?;
                    let mode = ring.registration_mode();
                    executor.spawn_ring(file, ring)?;
                    Ok(mode)
                }
                Backend::Psync => {
                    let max_io_bytes = config.max_io_bytes;
                    for index in 0..config.queue_depth {
                        let file = file.clone();
                        executor.spawn(format!("ts-disk-io-{index}"), move |shared| {
                            let file = RingFile {
                                file: Some(file),
                                shared,
                            };
                            psync::run(
                                shared,
                                file.file.as_ref().expect("worker holds disk file"),
                                max_io_bytes,
                            );
                        })?;
                    }
                    Ok(RegistrationMode::Unregistered)
                }
            }
        })();
        match started {
            Ok(mode) => executor.registration_mode = mode,
            Err(error) => {
                executor.abort_start();
                return Err(error);
            }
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
                tracing::error!(
                    worker = worker_name.as_str(),
                    panic = dispatch::panic_message(payload.as_ref()),
                    "disk worker thread panicked during start rollback"
                );
                dispatch::discard_panic(payload);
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

    #[cfg(test)]
    pub(super) fn new(
        shared: Arc<Shared>,
        pieces: Pieces,
        file_size: u64,
        max_io_bytes: usize,
    ) -> Self {
        Self::with_split_limits(
            shared,
            pieces,
            file_size,
            max_io_bytes.min(DEFAULT_READ_MAX_IO_BYTES),
            max_io_bytes,
        )
    }

    fn with_split_limits(
        shared: Arc<Shared>,
        pieces: Pieces,
        file_size: u64,
        read_max_io_bytes: usize,
        write_max_io_bytes: usize,
    ) -> Self {
        Self {
            shared,
            pieces,
            file_size,
            read_max_io_bytes,
            write_max_io_bytes,
            registration_mode: RegistrationMode::Unregistered,
            lifecycle: Arc::new(Lifecycle::default()),
        }
    }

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
        check_fail_spawn(&name).map_err(StartError::Thread)?;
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
        let (chunks, coalesced_spans) = self.split_job(&job)?;
        let coalesced_ios = if !coalesced_spans.is_empty() {
            job.ios
        } else {
            Vec::new()
        };
        let mut queues = self.shared.queues.lock();
        if queues.closing() {
            drop(queues);
            return Err(SubmitError::Closed);
        }
        let id = queues.admit_with_coalescing(
            job.direction,
            chunks,
            coalesced_ios,
            coalesced_spans,
            Box::new(done),
            Instant::now(),
        );
        drop(queues);
        self.shared.wake();
        Ok(JobId(id))
    }

    /// Validate every job before changing the queue. Assign contiguous job IDs
    /// in input order under one queue lock, then notify the backend once via
    /// `wake()`.
    /// An empty batch succeeds without locking or notifying, even after closing.
    ///
    /// On `Ok(ids)`, each callback runs once after its issued requests retire.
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
        let prepared = jobs
            .into_iter()
            .map(|(job, done)| {
                let (chunks, coalesced_spans) = self.split_job(&job)?;
                let coalesced_ios = if !coalesced_spans.is_empty() {
                    job.ios
                } else {
                    Vec::new()
                };
                Ok((
                    job.direction,
                    chunks,
                    coalesced_ios,
                    coalesced_spans,
                    Box::new(done) as dispatch::Done,
                ))
            })
            .collect::<Result<Vec<_>, SubmitError>>()?;
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        let mut submitted = Vec::with_capacity(prepared.len());
        let mut queues = self.shared.queues.lock();
        if queues.closing() {
            drop(queues);
            return Err(SubmitError::Closed);
        }
        let now = Instant::now();
        for (direction, chunks, coalesced_ios, coalesced_spans, done) in prepared {
            submitted.push(JobId(queues.admit_with_coalescing(
                direction,
                chunks,
                coalesced_ios,
                coalesced_spans,
                done,
                now,
            )));
        }
        drop(queues);
        self.shared.wake();
        Ok(submitted)
    }

    fn split_job(&self, job: &Job) -> Result<(Vec<Chunk>, BTreeMap<usize, usize>), SubmitError> {
        if job.ios.is_empty() {
            return Err(SubmitError::Empty);
        }
        let max_io_bytes = match job.direction {
            Direction::Read => self.read_max_io_bytes,
            Direction::Write => self.write_max_io_bytes,
        };
        let mut chunks = Vec::with_capacity(job.ios.len());
        let mut coalesced_spans = BTreeMap::new();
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
            self.pieces
                .split_into(
                    io,
                    io_index,
                    job.direction,
                    max_io_bytes,
                    &mut chunks,
                    &mut coalesced_spans,
                )
                .ok_or(SubmitError::Unregistered(io))?;
        }
        Ok((chunks, coalesced_spans))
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
        Stats {
            uring_registration_mode: self.registration_mode,
            actual_bounce_io_bytes_total: self.shared.bounce_bytes.load(Ordering::Relaxed),
            ..self.shared.queues.lock().stats()
        }
    }

    /// Whether the executor stopped accepting I/O due to a Disk fault.
    pub fn degraded(&self) -> bool {
        self.shared.queues.lock().degraded()
    }

    /// Stop accepting I/O after a replica member reports degradation.
    /// Cancel queued work and keep issued chunks until they retire.
    pub fn degrade(&self) {
        self.report_cancelled(|queues| queues.degrade());
    }

    /// Cancel any remaining queued chunks and notify jobs that can report.
    /// Can be called repeatedly, including after a backend breakdown.
    pub fn cancel_queued(&self) {
        self.report_cancelled(|queues| queues.cancel_queued());
    }

    fn report_cancelled(&self, take: impl FnOnce(&mut dispatch::Queues) -> dispatch::Finished) {
        let current = thread::current().id();
        let mut _guard = None;
        let finished = {
            let mut state = self.lifecycle.state.lock();
            let finished = take(&mut self.shared.queues.lock());
            if !finished.is_empty() {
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
        if !finished.is_empty() {
            let record_panic = || {
                let mut state = self.lifecycle.state.lock();
                state.failure.get_or_insert(CloseError::CallbackPanic);
                self.lifecycle.changed.notify_all();
            };
            dispatch::report_with_on_panic(finished, record_panic);
        }
    }

    /// Whether the backend broke down and stopped admitting work.
    pub fn broken(&self) -> bool {
        self.shared.queues.lock().broken()
    }

    /// Whether this job has issued I/O whose retirement could not be confirmed.
    pub fn job_unretired(&self, job: JobId) -> bool {
        self.shared.queues.lock().job_unretired(job.0)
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
                    tracing::error!(%error, "starting the disk thread reaper failed");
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
                        tracing::error!(
                            panic = dispatch::panic_message(payload.as_ref()),
                            "disk cancellation callback panicked during close"
                        );
                        dispatch::discard_panic(payload);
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
            let abandoned = queues.has_inflight() || queues.unretired();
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
                            worker_panics.push((worker_name, panic_msg, payload));
                            lifecycle
                                .state
                                .lock()
                                .failure
                                .get_or_insert(CloseError::WorkerPanic);
                            lifecycle.changed.notify_all();
                        }
                    }
                    let queues = shared.queues.lock();
                    let abandoned = queues.has_inflight() || queues.unretired();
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
                    for (worker_name, panic_msg, payload) in worker_panics {
                        tracing::error!(
                            worker = worker_name.as_str(),
                            panic = panic_msg.as_str(),
                            "disk worker thread panicked"
                        );
                        dispatch::discard_panic(payload);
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
        tracing::error!(
            panic = dispatch::panic_message(payload.as_ref()),
            "retained disk memory lease destructor panicked during shutdown"
        );
        dispatch::discard_panic(payload);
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
                tracing::error!(
                    panic = dispatch::panic_message(extra.as_ref()),
                    "disk cancellation callback panicked during worker exit"
                );
                dispatch::discard_panic(extra);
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
        match self.close(CLOSE_TIMEOUT) {
            Ok(()) => {}
            Err(error) if error.is_memory_safe_to_unmap() => {
                tracing::warn!(%error, "disk executor closed after a drained fault");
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
                    if state.shutdown == Shutdown::ReaperFailed
                        || state.failure == Some(CloseError::Unretired)
                    {
                        std::mem::forget(std::mem::take(&mut state.leases));
                        Vec::new()
                    } else {
                        take_leases_if_safe_retired(&mut state)
                    }
                };
                drop_leases_contained(leases);
                tracing::warn!(
                    %error,
                    "disk executor dropped before shutdown confirmed retirement; \
                     retaining attached memory leases until retirement completes"
                );
            }
            Err(error) => {
                // Permanent unsafe failure (Unretired or ReaperFailed): retain
                // attached memory leases for the life of the process.
                {
                    let mut state = self.lifecycle.state.lock();
                    state.executor_dropped = true;
                    std::mem::forget(std::mem::take(&mut state.leases));
                }
                tracing::error!(
                    %error,
                    "disk executor shutdown did not confirm it is safe to unmap memory"
                );
            }
        }
    }
}

fn resolve_read_max_io_bytes(max_io_bytes: usize) -> Result<usize, StartError> {
    parse_read_max_io_bytes(
        max_io_bytes,
        std::env::var_os("TOKENSPEED_DISK_READ_MAX_IO_BYTES").as_deref(),
    )
}

fn parse_read_max_io_bytes(
    max_io_bytes: usize,
    raw: Option<&std::ffi::OsStr>,
) -> Result<usize, StartError> {
    let Some(value) = raw else {
        return Ok(max_io_bytes.min(DEFAULT_READ_MAX_IO_BYTES));
    };
    let bytes = value
        .to_str()
        .and_then(|text| text.parse::<usize>().ok())
        .filter(|&bytes| bytes > 0 && bytes <= PIECE_BYTES && bytes % ALIGNMENT == 0)
        .ok_or(StartError::Config(
            "TOKENSPEED_DISK_READ_MAX_IO_BYTES must be a positive multiple of 4096 up to 1 GiB",
        ))?;
    if bytes > max_io_bytes {
        return Err(StartError::Config(
            "TOKENSPEED_DISK_READ_MAX_IO_BYTES must not exceed max_io_bytes",
        ));
    }
    Ok(bytes)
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
            .split(io, 0, Direction::Read, 16 * ALIGNMENT)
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

    #[test]
    fn classify_hugetlb_pieces_validates_regions_like_pieces() {
        assert!(classify_hugetlb_pieces(&[]).is_err());
        assert!(classify_hugetlb_pieces(&[(ALIGNMENT, 0)]).is_err());
        assert!(classify_hugetlb_pieces(&[(ALIGNMENT + 1, ALIGNMENT)]).is_err());
        assert!(classify_hugetlb_pieces(&[(usize::MAX - ALIGNMENT + 1, 2 * ALIGNMENT)]).is_err());
        assert!(
            classify_hugetlb_pieces(&[(ALIGNMENT, 2 * ALIGNMENT), (2 * ALIGNMENT, ALIGNMENT)])
                .is_err()
        );
        let too_many: Vec<_> = (1..=MAX_PIECES + 1)
            .map(|piece| (piece * ALIGNMENT, ALIGNMENT))
            .collect();
        assert!(classify_hugetlb_pieces(&too_many).is_err());
        assert!(classify_hugetlb_pieces(&[(ALIGNMENT, (MAX_PIECES + 1) * PIECE_BYTES)]).is_err());

        use crate::memory::HugeTlbKind;

        let mem = crate::Memory::map(2 * ALIGNMENT).unwrap();
        let pieces = classify_hugetlb_pieces(&[(mem.address(), mem.size())]).unwrap();
        assert_eq!(
            pieces,
            vec![(mem.address(), mem.size(), HugeTlbKind::Ordinary)]
        );

        // Untouched anonymous mapping larger than 1 GiB exercises multi-piece
        // splitting against `/proc/self/maps` without committing physical RAM.
        let multi = crate::Memory::map(PIECE_BYTES + 2 * ALIGNMENT).unwrap();
        let multi_pieces = classify_hugetlb_pieces(&[(multi.address(), multi.size())]).unwrap();
        assert_eq!(
            multi_pieces,
            vec![
                (multi.address(), PIECE_BYTES, HugeTlbKind::Ordinary),
                (
                    multi.address() + PIECE_BYTES,
                    2 * ALIGNMENT,
                    HugeTlbKind::Ordinary
                ),
            ]
        );

        // Mixed Host range: synthetic HugeTLB VMA covering only one 1 GiB piece
        // flags that piece while leaving the ordinary sibling eligible for fixed
        // registration.
        let base = 1usize << 40;
        let len = PIECE_BYTES + 2 * ALIGNMENT;
        let to_kinds = |mask: Vec<bool>| {
            mask.into_iter()
                .map(|is_huge| {
                    if is_huge {
                        HugeTlbKind::HugeTlb
                    } else {
                        HugeTlbKind::Ordinary
                    }
                })
                .collect()
        };
        let first_huge = classify_hugetlb_pieces_with(&[(base, len)], |ranges| {
            to_kinds(crate::memory::mark_overlapping_ranges(
                ranges,
                &[(base, base + PIECE_BYTES)],
            ))
        })
        .unwrap();
        assert_eq!(
            first_huge,
            vec![
                (base, PIECE_BYTES, HugeTlbKind::HugeTlb),
                (base + PIECE_BYTES, 2 * ALIGNMENT, HugeTlbKind::Ordinary),
            ]
        );
        let second_huge = classify_hugetlb_pieces_with(&[(base, len)], |ranges| {
            to_kinds(crate::memory::mark_overlapping_ranges(
                ranges,
                &[(base + PIECE_BYTES, base + PIECE_BYTES + 2 * ALIGNMENT)],
            ))
        })
        .unwrap();
        assert_eq!(
            second_huge,
            vec![
                (base, PIECE_BYTES, HugeTlbKind::Ordinary),
                (base + PIECE_BYTES, 2 * ALIGNMENT, HugeTlbKind::HugeTlb),
            ]
        );
        let unknown_second = classify_hugetlb_pieces_with(&[(base, len)], |_| {
            vec![HugeTlbKind::Ordinary, HugeTlbKind::Unknown]
        })
        .unwrap();
        assert_eq!(
            unknown_second,
            vec![
                (base, PIECE_BYTES, HugeTlbKind::Ordinary),
                (base + PIECE_BYTES, 2 * ALIGNMENT, HugeTlbKind::Unknown),
            ]
        );
    }

    #[test]
    fn pieces_new_with_skip_fixed_sorts_heterogeneous_flags_and_splits_over_1_gib() {
        let low = 1usize << 40;
        let high = low + 4 * PIECE_BYTES;
        let pieces = Pieces::new_with_skip_fixed(&[
            (high, 2 * ALIGNMENT, true),
            (low, PIECE_BYTES + 2 * ALIGNMENT, false),
        ])
        .unwrap();
        let spans: Vec<_> = pieces.iter().collect();
        assert_eq!(
            spans,
            vec![
                (low, low + PIECE_BYTES),
                (low + PIECE_BYTES, low + PIECE_BYTES + 2 * ALIGNMENT),
                (high, high + 2 * ALIGNMENT),
            ]
        );
        assert_eq!(pieces.skip_fixed_flags(), Some(&[false, false, true][..]));
    }

    #[test]
    fn start_with_skip_fixed_flags_round_trips_on_psync_and_io_uring() {
        struct ScratchFile(std::path::PathBuf);
        impl Drop for ScratchFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let pattern: Vec<u8> = (0..ALIGNMENT)
            .map(|i| ((i * 41 + 9) & 0xff) as u8)
            .collect();
        for (idx, (backend, flag)) in [
            (Backend::Psync, true),
            (Backend::Psync, false),
            (Backend::IoUring, true),
        ]
        .into_iter()
        .enumerate()
        {
            let scratch = ScratchFile(dir.join(format!(
                "ts-disk-start-with-flags-{}-{idx}",
                std::process::id()
            )));
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let mut src = crate::Memory::map(ALIGNMENT).unwrap();
            let dst = crate::Memory::map(ALIGNMENT).unwrap();
            src.write_at(0, &pattern);
            let executor = Executor::start_with_skip_fixed_flags(
                file,
                &[
                    (src.address(), src.size(), flag),
                    (dst.address(), dst.size(), flag),
                ],
                ExecutorConfig {
                    backend,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();
            if backend == Backend::IoUring && flag {
                assert_eq!(
                    executor.stats().uring_registration_mode,
                    RegistrationMode::Unregistered
                );
            }
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: 0,
                            address: src.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| {
                        let _ = tx.send(report.outcome);
                    },
                )
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![Io {
                            file_offset: 0,
                            address: dst.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| {
                        let _ = tx.send(report.outcome);
                    },
                )
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
            let mut got = vec![0u8; ALIGNMENT];
            dst.read_at(0, &mut got);
            assert_eq!(got, pattern);
            assert_eq!(executor.stats().actual_bounce_io_bytes_total, 0);
            executor.close(Duration::from_secs(5)).unwrap();
        }
    }

    use std::{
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
                    let mut finished = Vec::new();
                    queues.finish(chunk, Ok(()), &mut finished);
                    finished
                };
                ready_tx.send(()).unwrap();
                report.recv_timeout(timeout).unwrap();
                dispatch::report(finished);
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
        // Caught panic payload is dropped inside an unwind guard so a
        // panicking payload destructor is contained without aborting. The
        // closer drops it only after every cancellation callback has run.
        assert_eq!(dropped.recv_timeout(timeout), Ok(()));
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
        assert_eq!(dropped.try_recv(), Ok(()));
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
        let files =
            [(Backend::IoUring, "uring"), (Backend::Psync, "psync")].map(|(backend, tag)| {
                let path = dir.join(format!("ts-disk-start-hole-{tag}-{}", std::process::id()));
                let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
                std::fs::remove_file(&path).unwrap();
                (backend, file)
            });
        assert_eq!(
            // SAFETY: this is the upper half of the reservation we own.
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
            let _fixed =
                (backend == Backend::IoUring).then(|| crate::uring::FIXED_BUFFER_TESTS.lock());
            let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
            std::fs::remove_file(&path).unwrap();
            let _reset = ResetHook;
            set_fail_spawn_name(Some(fail_on.to_owned()));
            let mut config = start_config(backend);
            config.queue_depth = queue_depth;
            let err = Executor::start(file, &[(memory.address(), memory.size())], config)
                .err()
                .expect("start must fail on injected thread EAGAIN");
            assert!(matches!(err, StartError::Thread(_)));
        }

        // Eager `CopyPool` startup when a piece requires bounce I/O at
        // registration: failing mid-CopyPool or on `ts-disk-uring` afterwards
        // joins already-spawned threads and releases `DiskFile`'s exclusive flock.
        let page_size = crate::memory::page_size();
        let bounce_mem = crate::memory::Memory::map(page_size.max(ALIGNMENT)).unwrap();
        assert_eq!(
            // SAFETY: the range is the whole of `bounce_mem`, a mapping this test owns.
            unsafe {
                libc::mprotect(
                    bounce_mem.address() as *mut libc::c_void,
                    bounce_mem.size(),
                    libc::PROT_READ,
                )
            },
            0
        );
        let bounce_path = dir.join(format!(
            "ts-disk-start-bounce-rollback-{}",
            std::process::id()
        ));
        for fail_on in ["ts-disk-copy-1", "ts-disk-uring"] {
            use std::os::fd::{FromRawFd, OwnedFd};

            let _fixed = crate::uring::FIXED_BUFFER_TESTS.lock();
            let file = DiskFile::create(&bounce_path, ALIGNMENT as u64).unwrap();
            // Simulate a fork-only child inheriting the open file description.
            // SAFETY: `file.raw_fd()` is a live open descriptor.
            let dup_fd = unsafe { libc::dup(file.raw_fd()) };
            assert!(dup_fd >= 0);
            // SAFETY: `dup` returned a new owned descriptor.
            let _inherited = unsafe { OwnedFd::from_raw_fd(dup_fd) };
            let _reset = ResetHook;
            set_fail_spawn_name(Some(fail_on.to_owned()));
            let mut config = start_config(Backend::IoUring);
            config.queue_depth = 2;
            let err = Executor::start(file, &[(bounce_mem.address(), bounce_mem.size())], config)
                .err()
                .expect("start must fail on injected bounce/ring thread EAGAIN");
            assert!(matches!(err, StartError::Thread(_)));
            // Re-acquiring the exclusive flock on the same path while `_inherited`
            // stays open proves rollback dropped `Ring`, `CopyPool`, and `DiskFile`
            // and explicitly executed `flock(LOCK_UN)`.
            let relocked = DiskFile::create(&bounce_path, ALIGNMENT as u64).unwrap();
            drop(relocked);
            drop(_inherited);
        }
        let _ = std::fs::remove_file(&bounce_path);

        // Clean proven-retirement close unlocks even while an inherited open
        // file description stays open; unretired RingFile teardown preserves
        // the exclusive lock so another instance cannot reopen the backing file.
        {
            use std::os::fd::{FromRawFd, OwnedFd};

            let clean_path = dir.join(format!(
                "ts-disk-clean-unlock-inherited-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&clean_path);
            let file = DiskFile::create(&clean_path, ALIGNMENT as u64).unwrap();
            // SAFETY: `file.raw_fd()` is a live open descriptor.
            let dup_fd = unsafe { libc::dup(file.raw_fd()) };
            assert!(dup_fd >= 0);
            // SAFETY: `dup` returned a new owned descriptor.
            let _inherited = unsafe { OwnedFd::from_raw_fd(dup_fd) };
            let executor = Executor::start(
                file,
                &[(memory.address(), memory.size())],
                start_config(Backend::Psync),
            )
            .unwrap();
            assert_eq!(executor.close(Duration::from_secs(5)), Ok(()));
            // Clean close unlocked the open file description even with `_inherited` open.
            let reopened = DiskFile::create(&clean_path, ALIGNMENT as u64).unwrap();
            drop(reopened);
            drop(_inherited);

            // Unretired teardown preserves the lock on the leaked DiskFile.
            let unretired_file = Arc::new(DiskFile::create(&clean_path, ALIGNMENT as u64).unwrap());
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: 1,
                    write_depth: 1,
                },
                None,
            ));
            shared.mark_unretired();
            let guard = RingFile {
                file: Some(unretired_file),
                shared: &shared,
            };
            drop(guard);
            assert!(matches!(
                DiskFile::create(&clean_path, ALIGNMENT as u64),
                Err(crate::FileError::Lock { .. })
            ));
            let _ = std::fs::remove_file(&clean_path);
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
    fn unrecovered_media_read_error_is_a_device_fault() {
        assert!(IoError::Os(libc::ENODATA).is_device_fault());
    }

    #[test]
    fn cancel_queued_and_degrade_deliver_reports_once_after_admission_breaks() {
        for cancel in [Executor::cancel_queued, Executor::degrade] {
            let (executor, _) = executor_with_worker(|_| {});
            let (tx, rx) = mpsc::channel();
            queue_write(&executor, move |report| tx.send(report.outcome).unwrap());
            executor.shared.queues.lock().mark_broken();
            cancel(&executor);
            cancel(&executor);
            assert_eq!(rx.try_iter().collect::<Vec<_>>(), [Err(IoError::Cancelled)]);
            assert_eq!(executor.stats().cancelled_jobs, 1);
        }
    }

    #[test]
    fn worker_panic_payload_reentering_close_does_not_deadlock_reaper() {
        struct CloseOnDrop(Arc<Executor>);
        impl Drop for CloseOnDrop {
            fn drop(&mut self) {
                let _ = self.0.close(Duration::from_secs(5));
            }
        }

        let timeout = Duration::from_secs(5);
        let (tx, rx) = mpsc::channel::<Arc<Executor>>();
        let (executor, _) = executor_with_worker(move |_| {
            let held = rx.recv_timeout(timeout).unwrap();
            panic::panic_any(CloseOnDrop(held));
        });
        let executor = Arc::new(executor);
        tx.send(executor.clone()).unwrap();
        let start = Instant::now();
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "reaper waited on CloseOnDrop: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn split_job_coalesces_adjacent_ios_within_piece_and_caps_reads_at_one_mib() {
        const MIB: usize = 1 << 20;
        const Q: usize = 256 * 1024;
        const BLOCK: usize = 16 * 1024;
        let base = 1 << 30;
        let pieces = Pieces::new(&[(base, 16 * MIB)]).unwrap();
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 4,
                write_depth: 2,
            },
            None,
        ));
        let executor = Executor::new(shared, pieces, (16 * MIB) as u64, 4 * MIB);
        let io = |off: usize, addr: usize, len: usize| Io {
            file_offset: off as u64,
            address: addr,
            len,
        };
        let shape = |chunks: &[Chunk]| {
            chunks
                .iter()
                .map(|c| (c.io_index, c.file_offset, c.address - base, c.len))
                .collect::<Vec<_>>()
        };

        // 256 x 16 KiB adjacent `Io`s via `split_job` coalesce into 4 x 1 MiB
        // read chunks and 1 x 4 MiB write chunk, tracking exact row spans.
        let small_ios: Vec<_> = (0..256)
            .map(|i| io(i * BLOCK, base + i * BLOCK, BLOCK))
            .collect();
        let (read_chunks, read_spans) = executor
            .split_job(&Job {
                direction: Direction::Read,
                ios: small_ios.clone(),
            })
            .unwrap();
        assert_eq!(
            shape(&read_chunks),
            (0..4)
                .map(|i| (i * 64, (i * MIB) as u64, i * MIB, MIB))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            read_spans,
            BTreeMap::from([(0, 64), (64, 64), (128, 64), (192, 64)])
        );

        let (write_chunks, write_spans) = executor
            .split_job(&Job {
                direction: Direction::Write,
                ios: small_ios,
            })
            .unwrap();
        assert_eq!(shape(&write_chunks), vec![(0, 0, 0, 4 * MIB)]);
        assert_eq!(write_spans, BTreeMap::from([(0, 256)]));

        // Single-row reads split at 1 MiB while writes split at `write_max_io_bytes` (4 MiB).
        let (single_read, spans) = executor
            .split_job(&Job {
                direction: Direction::Read,
                ios: vec![io(0, base, 2 * MIB + 2 * Q)],
            })
            .unwrap();
        assert_eq!(
            shape(&single_read),
            vec![
                (0, 0, 0, MIB),
                (0, MIB as u64, MIB, MIB),
                (0, (2 * MIB) as u64, 2 * MIB, 2 * Q),
            ]
        );
        assert!(spans.is_empty());
        let (single_write, spans) = executor
            .split_job(&Job {
                direction: Direction::Write,
                ios: vec![io(0, base, 6 * MIB)],
            })
            .unwrap();
        assert_eq!(
            shape(&single_write),
            vec![(0, 0, 0, 4 * MIB), (0, (4 * MIB) as u64, 4 * MIB, 2 * MIB)]
        );
        assert!(spans.is_empty());

        // Split-row tail does not merge with a following adjacent `Io`, and
        // disjoint offsets never coalesce.
        let (after_split, spans) = executor
            .split_job(&Job {
                direction: Direction::Read,
                ios: vec![
                    io(0, base, MIB + Q),
                    io(MIB + Q, base + MIB + Q, Q),
                    io(MIB + 2 * Q, base + MIB + 2 * Q, Q),
                ],
            })
            .unwrap();
        assert_eq!(
            shape(&after_split),
            vec![
                (0, 0, 0, MIB),
                (0, MIB as u64, MIB, Q),
                (1, (MIB + Q) as u64, MIB + Q, 2 * Q),
            ]
        );
        assert_eq!(spans, BTreeMap::from([(1, 2)]));

        let (disjoint, spans) = executor
            .split_job(&Job {
                direction: Direction::Write,
                ios: vec![
                    io(0, base, ALIGNMENT),
                    io(2 * ALIGNMENT, base + ALIGNMENT, ALIGNMENT),
                ],
            })
            .unwrap();
        assert_eq!(disjoint.len(), 2);
        assert!(spans.is_empty());

        // Adjacent `Io`s across a 1 GiB piece boundary stay split across pieces.
        let two_base = 1 << 40;
        let two_pieces = Pieces::new(&[(two_base, PIECE_BYTES + MIB)]).unwrap();
        let mut cross = Vec::new();
        let mut cross_spans = BTreeMap::new();
        for (idx, (off, addr_off, len)) in
            [(0, PIECE_BYTES - 2 * Q, 2 * Q), (2 * Q, PIECE_BYTES, 2 * Q)]
                .into_iter()
                .enumerate()
        {
            two_pieces
                .split_into(
                    io(off, two_base + addr_off, len),
                    idx,
                    Direction::Read,
                    MIB,
                    &mut cross,
                    &mut cross_spans,
                )
                .unwrap();
        }
        assert_eq!(
            cross
                .iter()
                .map(|c| (c.io_index, c.piece, c.file_offset, c.len))
                .collect::<Vec<_>>(),
            vec![(0, 0, 0, 2 * Q), (1, 1, (2 * Q) as u64, 2 * Q)]
        );
        assert!(cross_spans.is_empty());

        assert_eq!(parse_read_max_io_bytes(4 * MIB, None).unwrap(), MIB);
        assert_eq!(
            parse_read_max_io_bytes(4 * MIB, Some(std::ffi::OsStr::new("2097152"))).unwrap(),
            2 * MIB
        );
        assert!(matches!(
            parse_read_max_io_bytes(MIB, Some(std::ffi::OsStr::new("4194304"))),
            Err(StartError::Config(
                "TOKENSPEED_DISK_READ_MAX_IO_BYTES must not exceed max_io_bytes"
            ))
        ));
        assert!(parse_read_max_io_bytes(4 * MIB, Some(std::ffi::OsStr::new("500"))).is_err());
    }

    #[test]
    fn coalesced_read_isolates_middle_efault_row_across_backends() {
        const MIB: usize = 1 << 20;
        let page_size = crate::memory::page_size();
        let block = (16 * 1024).max(page_size);
        let row_count = MIB / block;
        let bad_row = row_count / 2;
        let bad_off = bad_row * block;
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);

        for backend in [Backend::IoUring, Backend::Psync] {
            let _fixed =
                (backend == Backend::IoUring).then(|| crate::uring::FIXED_BUFFER_TESTS.lock());
            let path = dir.join(format!(
                "ts-disk-coalesce-efault-{backend:?}-{}",
                std::process::id()
            ));
            let file = DiskFile::create(&path, MIB as u64).unwrap();
            let expected: Vec<u8> = (0..MIB)
                .map(|i| (i.wrapping_mul(37).wrapping_add(i >> 11)) as u8)
                .collect();
            std::fs::write(&path, &expected).unwrap();
            let memory = crate::memory::Memory::map(MIB).unwrap();
            let base = memory.address();
            // Protect the middle row before `Executor::start` so `io_uring`
            // probes the mixed RW/RO piece onto bounce (instead of pinning RW
            // pages beforehand) and both backends surface real `EFAULT` on it.
            assert_eq!(
                // SAFETY: the block lies inside `memory`, a mapping this test owns.
                unsafe {
                    libc::mprotect(
                        (base + bad_off) as *mut libc::c_void,
                        block,
                        libc::PROT_READ,
                    )
                },
                0
            );
            let executor = Executor::start(
                file,
                &[(base, memory.size())],
                ExecutorConfig {
                    backend,
                    queue_depth: 8,
                    write_queue_depth: 4,
                    max_io_bytes: MIB,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();

            let ios: Vec<_> = (0..row_count)
                .map(|i| Io {
                    file_offset: (i * block) as u64,
                    address: base + i * block,
                    len: block,
                })
                .collect();
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios,
                    },
                    move |rep| tx.send(rep).unwrap(),
                )
                .unwrap();
            let rep = rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(
                // SAFETY: the block lies inside `memory`, a mapping this test owns.
                unsafe {
                    libc::mprotect(
                        (base + bad_off) as *mut libc::c_void,
                        block,
                        libc::PROT_READ | libc::PROT_WRITE,
                    )
                },
                0
            );
            assert_eq!(rep.outcome, Err(IoError::Os(libc::EFAULT)));
            assert!(!executor.degraded());
            let mut want = vec![RowOutcome::Ok; row_count];
            want[bad_row] = RowOutcome::Skipped;
            assert_eq!(rep.rows, want);
            let mut actual = vec![0u8; MIB];
            memory.read_at(0, &mut actual);
            for row in 0..row_count {
                if row != bad_row {
                    let lo = row * block;
                    assert_eq!(&actual[lo..lo + block], &expected[lo..lo + block]);
                }
            }
            executor.close(Duration::from_secs(30)).unwrap();
            let _ = std::fs::remove_file(&path);
        }
    }
}
