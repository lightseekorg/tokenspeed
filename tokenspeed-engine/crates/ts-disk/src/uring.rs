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

//! The io_uring backend: one thread owns a ring with the memory registered
//! as fixed buffers, keeps up to `depth` requests in flight, and waits in
//! the kernel for the next completion. A poll of the executor's eventfd
//! stays armed in the ring, so new work wakes the thread like a completion
//! does. The file is not registered and there is no SQPOLL: the kernels and
//! container policies in use refuse fixed files (EBADF) and unprivileged
//! SQPOLL.

use std::{
    collections::VecDeque,
    io,
    os::fd::{AsRawFd, RawFd},
    sync::Arc,
    time::{Duration, Instant},
};

use io_uring::{opcode, squeue, types, IoUring};

use crate::{
    dispatch::{self, Chunk, Finished, Queues, Shared},
    executor::{Direction, IoError, Pieces},
    file::{short_io, DiskFile, ALIGNMENT},
    memory::Memory,
};

/// Maximum single-iovec length registered with `io_uring_register_buffers`.
const MAX_FIXED_BOUNCE_BYTES: usize = 1 << 30;

/// The user data of the eventfd poll; requests use their slot index.
const WAKE_UP: u64 = u64::MAX;

/// Upper bound on transient `EINTR`/`EAGAIN` retries per chunk so a broken
/// device cannot livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

const SUBMIT_STALL_LIMIT: Duration = Duration::from_secs(1);
const SUBMIT_BACKOFF_MIN: Duration = Duration::from_micros(50);
const SUBMIT_BACKOFF_MAX: Duration = Duration::from_millis(5);

#[derive(Default)]
struct SubmitRetry {
    stalled_at: Option<Instant>,
    backoff: Duration,
}

impl SubmitRetry {
    /// Retry interrupted waits immediately. Back off on resource errors only
    /// while unsubmitted SQEs stop making progress. Linux can return ENOMEM
    /// when it cannot allocate a request, leaving its SQE queued.
    fn delay(
        &mut self,
        result: io::Result<usize>,
        progressed: bool,
        has_pending_sqes: bool,
        now: Instant,
    ) -> io::Result<Duration> {
        let Err(error) = result else {
            *self = Self::default();
            return Ok(Duration::ZERO);
        };
        match error.raw_os_error() {
            Some(libc::EINTR) => {
                if progressed {
                    *self = Self::default();
                }
                Ok(Duration::ZERO)
            }
            Some(libc::EAGAIN | libc::EBUSY | libc::ENOMEM) => {
                if progressed || !has_pending_sqes {
                    *self = Self::default();
                    return Ok(Duration::ZERO);
                }
                let stalled_at = *self.stalled_at.get_or_insert(now);
                let remaining =
                    SUBMIT_STALL_LIMIT.saturating_sub(now.saturating_duration_since(stalled_at));
                if remaining.is_zero() {
                    return Err(error);
                }
                self.backoff = (self.backoff * 2).clamp(SUBMIT_BACKOFF_MIN, SUBMIT_BACKOFF_MAX);
                Ok(self.backoff.min(remaining))
            }
            _ => Err(error),
        }
    }
}

/// Linux `ioprio` encoding (`class << 13 | level`): foreground reads run at
/// best-effort level 0, background cleaning writes at best-effort level 7
/// (lowest best-effort priority, avoiding idle-class starvation under BFQ /
/// mq-deadline).
const IOPRIO_READ: u16 = 2 << 13;
const IOPRIO_WRITE: u16 = (2 << 13) | 7;

/// One in-flight request in a ring slot, tracking progress across short I/Os.
#[derive(Clone, Copy)]
struct InFlight {
    chunk: Chunk,
    done: usize,
    retries: u8,
    sq_sequence: u64,
}

enum BufferMode {
    /// Caller's registered memory pieces are pinned directly in io_uring fixed buffers.
    FixedCaller,
    /// Caller's memory is VM_PFNMAP/VM_IO (e.g. Ascend `torch_npu` `/dev/davinci_manager`)
    /// which Linux `O_DIRECT` rejects with `EFAULT`. Stage each slot through a page-aligned
    /// anonymous `mmap` bounce pool (registered as a single fixed buffer when possible).
    Bounce {
        pool: Memory,
        slot_size: usize,
        fixed: bool,
    },
}

impl BufferMode {
    fn bounce_slot_addr(&self, slot: usize) -> Option<usize> {
        match self {
            Self::Bounce {
                pool, slot_size, ..
            } => Some(pool.address() + slot * slot_size),
            Self::FixedCaller => None,
        }
    }

    #[cfg(test)]
    fn is_bounce(&self) -> bool {
        matches!(self, Self::Bounce { .. })
    }
}

pub(crate) struct Ring {
    ring: IoUring,
    fd: RawFd,
    depth: usize,
    max_io_bytes: usize,
    mode: BufferMode,
    r_disabled: bool,
}

fn allocate_bounce_mode(
    ring: &IoUring,
    depth: usize,
    max_io_bytes: usize,
) -> io::Result<BufferMode> {
    let total = depth
        .checked_mul(max_io_bytes)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    let pool = Memory::map(total)?;
    let fixed = if total <= MAX_FIXED_BOUNCE_BYTES {
        let iov = libc::iovec {
            iov_base: pool.address() as *mut libc::c_void,
            iov_len: pool.size(),
        };
        // SAFETY: `pool` stays mapped until after `ring` is dropped (or both are forgotten on breakdown).
        match unsafe { ring.submitter().register_buffers(&[iov]) } {
            Ok(()) => true,
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::ENOMEM | libc::EINVAL | libc::E2BIG | libc::EPERM)
                ) =>
            {
                tracing::warn!(
                    %error,
                    bounce_bytes = total,
                    "io_uring register_buffers failed on bounce pool; using non-fixed O_DIRECT on bounce pool"
                );
                false
            }
            Err(error) => return Err(error),
        }
    } else {
        false
    };
    Ok(BufferMode::Bounce {
        pool,
        slot_size: max_io_bytes,
        fixed,
    })
}

fn build_ring(entries: u32) -> io::Result<(IoUring, bool)> {
    // Linux >= 6.1: bind single-issuer ownership when `Ring::run` activates on
    // its dedicated worker thread, avoiding cross-thread kernel ring locks.
    match IoUring::builder()
        .setup_single_issuer()
        .setup_defer_taskrun()
        .setup_r_disabled()
        .build(entries)
    {
        Ok(ring) => return Ok((ring, true)),
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {}
        Err(error) => return Err(error),
    }
    // Linux 5.19..6.0 fallback: cooperative task_work without IPI interrupts.
    match IoUring::builder().setup_coop_taskrun().build(entries) {
        Ok(ring) => return Ok((ring, false)),
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {}
        Err(error) => return Err(error),
    }
    Ok((IoUring::new(entries)?, false))
}

impl Ring {
    pub(crate) fn new(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
    ) -> io::Result<Self> {
        // One entry beyond the requests for the armed wake-up poll.
        let entries = u32::try_from((depth + 1).next_power_of_two())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let (ring, r_disabled) = build_ring(entries)?;
        let buffers: Vec<libc::iovec> = pieces
            .iter()
            .map(|(start, end)| libc::iovec {
                iov_base: start as *mut libc::c_void,
                iov_len: end - start,
            })
            .collect();
        // SAFETY: the executor's caller keeps the memory mapped until close
        // succeeds (`Executor::start`), and a failed close leaks this ring.
        // `EFAULT` signals VM_PFNMAP/VM_IO device-pinned memory (e.g. Ascend
        // `torch_npu` `/dev/davinci_manager`), which Linux `O_DIRECT` also
        // rejects on non-fixed Read/Write -> stage through an anonymous mmap
        // bounce pool (RFC 0006). Other registration errors on the caller's
        // buffers (such as ENOMEM from a low RLIMIT_MEMLOCK) propagate
        // explicitly; on the anonymous bounce pool, memlock/limit errors
        // degrade to non-fixed O_DIRECT while unexpected errors like EFAULT
        // propagate.
        let mode = match unsafe { ring.submitter().register_buffers(&buffers) } {
            Ok(()) => BufferMode::FixedCaller,
            Err(error) if error.raw_os_error() == Some(libc::EFAULT) => {
                let bounce = allocate_bounce_mode(&ring, depth, max_io_bytes)?;
                let bounce_fixed = matches!(bounce, BufferMode::Bounce { fixed: true, .. });
                tracing::warn!(
                    %error,
                    pieces = buffers.len(),
                    bounce_bytes = depth * max_io_bytes,
                    bounce_fixed,
                    "io_uring register_buffers failed with EFAULT (device-pinned VM_PFNMAP/VM_IO memory); \
                     staging O_DIRECT through anonymous mmap bounce pool"
                );
                bounce
            }
            Err(error) => return Err(error),
        };
        Ok(Self {
            ring,
            fd: file.raw_fd(),
            depth,
            max_io_bytes,
            mode,
            r_disabled,
        })
    }

    #[cfg(test)]
    fn new_bounce(file: &DiskFile, depth: usize, max_io_bytes: usize) -> io::Result<Self> {
        let entries = u32::try_from((depth + 1).next_power_of_two())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let (ring, r_disabled) = build_ring(entries)?;
        let mode = allocate_bounce_mode(&ring, depth, max_io_bytes)?;
        Ok(Self {
            ring,
            fd: file.raw_fd(),
            depth,
            max_io_bytes,
            mode,
            r_disabled,
        })
    }

    pub(crate) fn run(self, shared: &Arc<Shared>) {
        self.run_with_submit(shared, |ring| {
            let result = ring.submit_and_wait(1);
            let completions = ring
                .completion()
                .map(|cqe| (cqe.user_data(), cqe.result()))
                .collect();
            (result, completions)
        });
    }

    fn run_with_submit(
        self,
        shared: &Arc<Shared>,
        submit: impl FnMut(&mut IoUring) -> (io::Result<usize>, Vec<(u64, i32)>),
    ) {
        Worker {
            slots: vec![None; self.depth],
            free: (0..self.depth).rev().collect(),
            retries: VecDeque::new(),
            to_issue: VecDeque::with_capacity(self.depth),
            outcomes: Vec::with_capacity(self.depth),
            sq_tail: 0,
            sq_head: 0,
            ring: Some(self),
            shared,
        }
        .run(submit);
    }
}

struct Worker<'a> {
    ring: Option<Ring>,
    slots: Vec<Option<InFlight>>,
    free: Vec<usize>,
    retries: VecDeque<InFlight>,
    to_issue: VecDeque<InFlight>,
    outcomes: Vec<(Chunk, Result<(), IoError>)>,
    sq_tail: u64,
    sq_head: u64,
    shared: &'a Arc<Shared>,
}

impl Worker<'_> {
    fn run(
        &mut self,
        mut submit: impl FnMut(&mut IoUring) -> (io::Result<usize>, Vec<(u64, i32)>),
    ) {
        let shared = self.shared;
        let ring = self.ring.as_ref().expect("the worker owns a ring");
        if ring.r_disabled {
            if let Err(error) = ring.ring.submitter().register_enable_rings() {
                tracing::error!(%error, "io_uring register_enable_rings failed");
                dispatch::report(self.break_down());
                return;
            }
        }
        let eventfd = shared
            .eventfd
            .as_ref()
            .expect("the io_uring backend wakes through an eventfd")
            .as_raw_fd();
        let mut armed = false;
        let mut submit_retry = SubmitRetry::default();
        let mut finished = Vec::new();
        loop {
            if self.prepare(armed, &mut finished) {
                dispatch::report(finished);
                break;
            }
            self.push_submissions(eventfd, &mut armed);
            // Retiring a retry can finish the last job with no I/O to wake us.
            // Callbacks run with no queue or ring borrow held.
            dispatch::report(std::mem::take(&mut finished));

            let previous_head = self.sq_head;
            let ring = self.ring.as_mut().expect("the worker owns a ring");
            let (submitted, completions) = submit(&mut ring.ring);
            let has_pending_sqes = self.refresh_sq_head();
            let mut delay = submit_retry.delay(
                submitted,
                self.sq_head > previous_head || !completions.is_empty(),
                has_pending_sqes,
                Instant::now(),
            );
            for (user_data, result) in completions {
                if user_data == WAKE_UP {
                    armed = false;
                    // Drain before the next queue check. A wake after the
                    // drain stays readable for the next one-shot poll.
                    let wake = if result < 0 {
                        Err(io::Error::from_raw_os_error(-result))
                    } else {
                        drain_eventfd(eventfd)
                    };
                    if let Err(error) = wake {
                        delay = Err(error);
                    }
                } else {
                    self.reap_data(user_data, result);
                }
            }
            if let Err(error) = delay {
                tracing::error!(%error, "io_uring submission or wake-up failed");
                dispatch::report(self.break_down());
                break;
            }
            if !self.outcomes.is_empty() {
                let mut queues = shared.queues.lock();
                for (chunk, outcome) in self.outcomes.drain(..) {
                    queues.finish(chunk, outcome, &mut finished);
                }
            }
            shared.work.notify_all();
            dispatch::report(std::mem::take(&mut finished));
            let delay = delay.expect("submission errors break down the worker");
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }

    /// Stage retries and new chunks in the order they will enter the SQ.
    /// Returns true when shutdown has drained all data requests.
    fn prepare(&mut self, armed: bool, finished: &mut Finished) -> bool {
        let ring = self.ring.as_mut().expect("the worker owns a ring");
        let sq_space = {
            let submission = ring.ring.submission();
            let available = submission.capacity() - submission.len();
            available.saturating_sub(usize::from(!armed))
        };
        let max_issue = self.free.len().min(sq_space);
        let mut queues = self.shared.queues.lock();
        let mut retired_retry = false;
        while self.to_issue.len() < max_issue {
            let inflight = match self.retries.pop_front() {
                Some(inflight) if !queues.can_retry(inflight.chunk) => {
                    queues.finish(inflight.chunk, Err(IoError::Cancelled), finished);
                    retired_retry = true;
                    continue;
                }
                Some(inflight) => inflight,
                None => match queues.next(self.shared.limits) {
                    Some(chunk) => InFlight {
                        chunk,
                        done: 0,
                        retries: 0,
                        sq_sequence: 0,
                    },
                    None => break,
                },
            };
            self.to_issue.push_back(inflight);
        }
        let drained = queues.closing()
            && queues.drained()
            && self.retries.is_empty()
            && self.to_issue.is_empty()
            && self.free.len() == ring.depth;
        drop(queues);
        if retired_retry || drained {
            self.shared.work.notify_all();
        }
        drained
    }

    fn push_submissions(&mut self, eventfd: RawFd, armed: &mut bool) {
        let ring = self.ring.as_mut().expect("the worker owns a ring");
        let mut submission = ring.ring.submission();
        if !*armed && !submission.is_full() {
            let poll = opcode::PollAdd::new(types::Fd(eventfd), libc::POLLIN as _)
                .build()
                .user_data(WAKE_UP);
            // SAFETY: the eventfd stays open while the ring can consume this SQE.
            unsafe { submission.push(&poll) }.expect("the ring has room for the wake-up");
            *armed = true;
            self.sq_tail += 1;
        }
        while let Some(mut inflight) = self.to_issue.front().copied() {
            let slot = self.free.pop().expect("a free slot was reserved");
            if let Some(bounce_addr) = ring.mode.bounce_slot_addr(slot) {
                let remaining = inflight.chunk.len - inflight.done;
                assert!(remaining <= ring.max_io_bytes);
                if inflight.chunk.direction == Direction::Write {
                    // SAFETY: source is registered memory and destination
                    // is this slot's owned bounce buffer.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (inflight.chunk.address + inflight.done) as *const u8,
                            bounce_addr as *mut u8,
                            remaining,
                        );
                    }
                }
            }
            let req = request(ring.fd, inflight, slot, &ring.mode).user_data(slot as u64);
            // SAFETY: the slot keeps the chunk and its buffer until retirement.
            unsafe { submission.push(&req) }.expect("the ring has an entry for every slot");
            inflight.sq_sequence = self.sq_tail;
            self.sq_tail += 1;
            self.slots[slot] = Some(inflight);
            self.to_issue.pop_front();
        }
    }

    /// Refresh the kernel head and report whether unsubmitted SQEs remain.
    fn refresh_sq_head(&mut self) -> bool {
        let Some(ring) = &mut self.ring else {
            return false;
        };
        // Without SQPOLL, only enter can advance the kernel head.
        let submission = ring.ring.submission();
        self.sq_head = self.sq_tail - submission.len() as u64;
        !submission.is_empty()
    }

    fn reap_data(&mut self, user_data: u64, result: i32) {
        let ring = self.ring.as_ref().expect("the worker owns a ring");
        let slot = usize::try_from(user_data).expect("a slot index");
        let mut inflight = self.slots[slot].expect("a completion of an issued request");
        let chunk = inflight.chunk;
        let remaining = chunk.len - inflight.done;
        let outcome = match usize::try_from(result) {
            Err(_)
                if matches!(-result, libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    && inflight.retries < MAX_TRANSIENT_RETRIES =>
            {
                inflight.retries += 1;
                None
            }
            Err(_) => Some(Err(IoError::Os(-result))),
            Ok(0) => Some(short_io(ring.fd, chunk, inflight.done)),
            Ok(n) if n <= remaining => {
                if chunk.direction == Direction::Read {
                    if let Some(address) = ring.mode.bounce_slot_addr(slot) {
                        assert!(n <= ring.max_io_bytes);
                        // SAFETY: this CQE confirms the kernel copied n bytes
                        // into the bounce slot. The caller's buffer is mapped.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                address as *const u8,
                                (chunk.address + inflight.done) as *mut u8,
                                n,
                            );
                        }
                    }
                }
                inflight.done += n;
                if n == remaining {
                    Some(Ok(()))
                } else if n % ALIGNMENT != 0 {
                    // O_DIRECT cannot resume from an unaligned offset.
                    Some(short_io(ring.fd, chunk, inflight.done))
                } else {
                    inflight.retries = 0;
                    None
                }
            }
            Ok(_) => Some(Err(IoError::Os(libc::EIO))),
        };
        match outcome {
            Some(outcome) => self.outcomes.push((chunk, outcome)),
            None => self.retries.push_back(inflight),
        }
        self.slots[slot] = None;
        self.free.push(slot);
    }

    fn break_down(&mut self) -> Finished {
        self.refresh_sq_head();
        let finished = {
            let mut queues = self.shared.queues.lock();
            let mut finished = queues.break_down();
            for (chunk, outcome) in self.outcomes.drain(..) {
                queues.finish(chunk, outcome, &mut finished);
            }
            for io in self.retries.drain(..).chain(self.to_issue.drain(..)) {
                queues.finish(io.chunk, Err(IoError::Cancelled), &mut finished);
            }
            retire_slots(&mut self.slots, self.sq_head, &mut queues, &mut finished);
            finished
        };
        if self.slots.iter().any(Option::is_some) {
            // Consumed SQEs without a CQE can still access the buffers.
            std::mem::forget(self.ring.take());
            std::mem::forget(std::mem::take(&mut self.slots));
            std::mem::forget(Arc::clone(self.shared));
        }
        self.shared.work.notify_all();
        finished
    }
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            dispatch::report(self.break_down());
        }
    }
}

fn retire_slots(
    slots: &mut [Option<InFlight>],
    sq_head: u64,
    queues: &mut Queues,
    finished: &mut Finished,
) {
    for slot in slots {
        if let Some(io) = *slot {
            if io.sq_sequence < sq_head {
                queues.retain_unretired(io.chunk);
            } else {
                *slot = None;
                queues.finish(io.chunk, Err(IoError::Cancelled), finished);
            }
        }
    }
}

fn drain_eventfd(eventfd: RawFd) -> io::Result<()> {
    let mut counter = 0u64;
    let count = std::mem::size_of::<u64>();
    loop {
        // SAFETY: the read writes at most eight bytes into the local counter.
        let n = unsafe { libc::read(eventfd, (&mut counter as *mut u64).cast(), count) };
        if n == count as isize {
            return Ok(());
        }
        let error = if n < 0 {
            io::Error::last_os_error()
        } else {
            io::Error::new(io::ErrorKind::InvalidData, "short eventfd transfer")
        };
        match error.kind() {
            io::ErrorKind::Interrupted => continue,
            io::ErrorKind::WouldBlock => return Ok(()),
            _ => return Err(error),
        }
    }
}

fn request(fd: RawFd, inflight: InFlight, slot: usize, mode: &BufferMode) -> squeue::Entry {
    let chunk = inflight.chunk;
    let remaining = chunk.len - inflight.done;
    let len = u32::try_from(remaining).expect("requests are at most 1 GiB");
    let file_offset = chunk.file_offset + inflight.done as u64;
    match mode {
        BufferMode::FixedCaller => {
            let address = chunk.address + inflight.done;
            match chunk.direction {
                Direction::Read => {
                    opcode::ReadFixed::new(types::Fd(fd), address as *mut u8, len, chunk.buffer)
                        .offset(file_offset)
                        .ioprio(IOPRIO_READ)
                        .build()
                }
                Direction::Write => {
                    opcode::WriteFixed::new(types::Fd(fd), address as *const u8, len, chunk.buffer)
                        .offset(file_offset)
                        .ioprio(IOPRIO_WRITE)
                        .build()
                }
            }
        }
        BufferMode::Bounce {
            pool,
            slot_size,
            fixed,
        } => {
            let address = pool.address() + slot * slot_size;
            match (chunk.direction, *fixed) {
                (Direction::Read, true) => {
                    opcode::ReadFixed::new(types::Fd(fd), address as *mut u8, len, 0)
                        .offset(file_offset)
                        .ioprio(IOPRIO_READ)
                        .build()
                }
                (Direction::Write, true) => {
                    opcode::WriteFixed::new(types::Fd(fd), address as *const u8, len, 0)
                        .offset(file_offset)
                        .ioprio(IOPRIO_WRITE)
                        .build()
                }
                (Direction::Read, false) => {
                    opcode::Read::new(types::Fd(fd), address as *mut u8, len)
                        .offset(file_offset)
                        .ioprio(IOPRIO_READ)
                        .build()
                }
                (Direction::Write, false) => {
                    opcode::Write::new(types::Fd(fd), address as *const u8, len)
                        .offset(file_offset)
                        .ioprio(IOPRIO_WRITE)
                        .build()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Write,
        os::unix::net::UnixStream,
        panic::{self, AssertUnwindSafe},
        path::PathBuf,
        sync::{mpsc, Arc},
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::{
        dispatch::{Chunk, Limits, Shared},
        executor::{new_eventfd, Executor, JobId, JobReport, RowOutcome},
        memory::Memory,
    };

    struct ScratchFile(PathBuf);
    impl ScratchFile {
        fn new(name: &str) -> Self {
            let dir = std::env::var_os("TS_DISK_TEST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            Self(dir.join(format!("ts-disk-uring-{}-{name}", std::process::id())))
        }
    }
    impl Drop for ScratchFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn transient_submit_errors_back_off_until_progress_or_a_bounded_stall() {
        let mut retry = SubmitRetry::default();
        let start = Instant::now();
        let error = |errno| Err(io::Error::from_raw_os_error(errno));
        assert_eq!(
            retry
                .delay(error(libc::EAGAIN), false, true, start)
                .unwrap(),
            SUBMIT_BACKOFF_MIN
        );
        assert_eq!(
            retry
                .delay(error(libc::ENOMEM), false, true, start)
                .unwrap(),
            2 * SUBMIT_BACKOFF_MIN
        );
        let progressed = start + SUBMIT_STALL_LIMIT;
        assert_eq!(
            retry.delay(Ok(1), true, true, progressed).unwrap(),
            Duration::ZERO
        );

        assert_eq!(
            retry
                .delay(error(libc::EAGAIN), false, true, progressed)
                .unwrap(),
            SUBMIT_BACKOFF_MIN
        );
        for _ in 0..16 {
            assert!(
                retry
                    .delay(error(libc::EAGAIN), false, true, progressed)
                    .unwrap()
                    <= SUBMIT_BACKOFF_MAX
            );
        }
        let stalled = progressed + SUBMIT_STALL_LIMIT;
        assert_eq!(
            retry
                .delay(error(libc::EBUSY), false, true, stalled)
                .unwrap_err()
                .raw_os_error(),
            Some(libc::EBUSY)
        );
        assert_eq!(
            retry
                .delay(error(libc::EIO), true, true, stalled)
                .unwrap_err()
                .raw_os_error(),
            Some(libc::EIO)
        );
    }

    #[test]
    fn interrupted_submissions_retry_immediately_regardless_of_pending_sqes() {
        let start = Instant::now();
        let error = |errno| Err(io::Error::from_raw_os_error(errno));
        for has_pending_sqes in [false, true] {
            let mut retry = SubmitRetry::default();
            for interval in 0..3 {
                let now = start + 2 * interval * SUBMIT_STALL_LIMIT;
                assert_eq!(
                    retry
                        .delay(error(libc::EINTR), false, has_pending_sqes, now)
                        .unwrap(),
                    Duration::ZERO
                );
            }
            let now = start + 6 * SUBMIT_STALL_LIMIT;
            assert_eq!(
                retry.delay(error(libc::EAGAIN), false, true, now).unwrap(),
                SUBMIT_BACKOFF_MIN
            );
            let stalled = now + SUBMIT_STALL_LIMIT;
            assert_eq!(
                retry
                    .delay(error(libc::EINTR), false, has_pending_sqes, stalled)
                    .unwrap(),
                Duration::ZERO
            );
            assert_eq!(
                retry
                    .delay(error(libc::EAGAIN), false, true, stalled)
                    .unwrap_err()
                    .raw_os_error(),
                Some(libc::EAGAIN)
            );
        }
    }

    #[test]
    fn resource_errors_only_stall_while_sqes_are_pending() {
        for errno in [libc::EAGAIN, libc::EBUSY, libc::ENOMEM] {
            let mut retry = SubmitRetry::default();
            let error = || Err(io::Error::from_raw_os_error(errno));
            let start = Instant::now();
            let later = start + 2 * SUBMIT_STALL_LIMIT;
            for now in [start, later] {
                assert_eq!(
                    retry.delay(error(), false, false, now).unwrap(),
                    Duration::ZERO
                );
            }
            assert_eq!(
                retry.delay(error(), false, true, later).unwrap(),
                SUBMIT_BACKOFF_MIN
            );
            let stalled = later + SUBMIT_STALL_LIMIT;
            assert_eq!(
                retry
                    .delay(error(), false, true, stalled)
                    .unwrap_err()
                    .raw_os_error(),
                Some(errno)
            );
            assert_eq!(
                retry.delay(error(), false, false, stalled).unwrap(),
                Duration::ZERO
            );
            assert_eq!(
                retry.delay(error(), false, true, stalled).unwrap(),
                SUBMIT_BACKOFF_MIN
            );
        }
    }

    #[test]
    fn submit_progress_retries_transient_errors_immediately_and_resets_backoff() {
        for errno in [libc::EINTR, libc::EBUSY] {
            let mut retry = SubmitRetry::default();
            let resource_error = || Err(io::Error::from_raw_os_error(libc::EBUSY));
            let error = || Err(io::Error::from_raw_os_error(errno));
            let start = Instant::now();
            assert_eq!(
                retry.delay(resource_error(), false, true, start).unwrap(),
                SUBMIT_BACKOFF_MIN
            );
            let now = start + SUBMIT_STALL_LIMIT;
            assert_eq!(
                retry.delay(error(), true, true, now).unwrap(),
                Duration::ZERO
            );
            assert_eq!(
                retry.delay(resource_error(), false, true, now).unwrap(),
                SUBMIT_BACKOFF_MIN
            );
        }
    }

    #[test]
    fn submit_retry_accepts_timestamps_at_or_before_stall_start() {
        let mut retry = SubmitRetry::default();
        let error = || Err(io::Error::from_raw_os_error(libc::EAGAIN));
        let earlier = Instant::now();
        let stalled_at = earlier + SUBMIT_STALL_LIMIT;

        assert_eq!(
            retry.delay(error(), false, true, stalled_at).unwrap(),
            SUBMIT_BACKOFF_MIN
        );
        assert_eq!(
            retry.delay(error(), false, true, earlier).unwrap(),
            2 * SUBMIT_BACKOFF_MIN
        );
    }

    #[test]
    fn drain_eventfd_reports_short_transfer_as_invalid_data() {
        let (mut writer, reader) = UnixStream::pair().unwrap();
        writer.write_all(&[1]).unwrap();

        let error = drain_eventfd(reader.as_raw_fd()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "short eventfd transfer");
    }

    fn make_chunk(direction: Direction, file_offset: u64, address: usize, len: usize) -> Chunk {
        Chunk {
            job: 0,
            io_index: 0,
            direction,
            file_offset,
            address,
            len,
            buffer: 0,
        }
    }

    fn test_shared(depth: usize) -> Arc<Shared> {
        Arc::new(Shared::new(
            Limits {
                depth,
                write_depth: 1,
            },
            Some(new_eventfd().unwrap()),
        ))
    }

    #[test]
    fn wakeup_after_queue_check_survives_poll_arming_and_is_drained() {
        let scratch = ScratchFile::new("poll-wake");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 1, ALIGNMENT).unwrap();
        let shared = test_shared(1);
        let (armed_tx, armed_rx) = mpsc::channel();
        let (submit_tx, submit_rx) = mpsc::channel();
        let executor = Executor::with_worker_for_test(shared.clone(), move |owner| {
            let mut first = true;
            ring.run_with_submit(owner, |ring| {
                if std::mem::take(&mut first) {
                    // The worker has checked the empty queues and prepared
                    // the poll, but the kernel has yet to consume its SQE.
                    armed_tx.send(()).unwrap();
                    submit_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                let submitted = ring.submit_and_wait(1);
                let completions = ring
                    .completion()
                    .map(|cqe| (cqe.user_data(), cqe.result()))
                    .collect();
                (submitted, completions)
            });
            drop(file);
        });

        armed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(move |report| done_tx.send(report.outcome).unwrap()),
            Instant::now(),
        );
        shared.wake();
        shared.wake();
        submit_tx.send(()).unwrap();
        let outcome = done_rx.recv_timeout(Duration::from_secs(5));
        let mut pollfd = libc::pollfd {
            fd: shared.eventfd.as_ref().unwrap().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: poll inspects one initialized descriptor without blocking.
        let ready = unsafe { libc::poll(&mut pollfd, 1, 0) };
        executor.close(Duration::from_secs(5)).unwrap();
        assert_eq!(outcome.unwrap(), Ok(()));
        assert_eq!(ready, 0);
    }

    #[test]
    fn breakdown_retires_only_unconsumed_sequences_across_u32_wraparound() {
        let wrap = u64::from(u32::MAX) + 1;
        let mut queues = Queues::default();
        let mut jobs = Vec::new();
        let mut slots = [1, wrap - 1, wrap, wrap + 1].map(|sq_sequence| {
            let (tx, rx) = mpsc::channel();
            let id = queues.admit(
                Direction::Read,
                [make_chunk(Direction::Read, 0, 0, ALIGNMENT)],
                Box::new(move |report| tx.send(report).unwrap()),
                Instant::now(),
            );
            jobs.push((id, rx));
            Some(InFlight {
                chunk: queues
                    .next(Limits {
                        depth: 4,
                        write_depth: 1,
                    })
                    .unwrap(),
                done: 0,
                retries: 0,
                sq_sequence,
            })
        });

        let mut finished = queues.break_down();
        retire_slots(&mut slots, wrap, &mut queues, &mut finished);
        dispatch::report(finished);

        for (slot, (id, rx)) in slots[..2].iter().zip(&jobs[..2]) {
            assert!(slot.is_some());
            assert!(queues.job_unretired(*id));
            assert_eq!(rx.try_recv().unwrap_err(), mpsc::TryRecvError::Empty);
        }
        for (slot, (id, rx)) in slots[2..].iter().zip(&jobs[2..]) {
            assert!(slot.is_none());
            assert!(!queues.job_unretired(*id));
            assert_eq!(rx.try_recv().unwrap().outcome, Err(IoError::Cancelled));
        }
    }

    #[test]
    fn callback_panic_retains_only_consumed_slots_and_wakes_waiters() {
        let scratch = ScratchFile::new("callback-panic");
        let file = DiskFile::create(&scratch.0, 3 * ALIGNMENT as u64).unwrap();
        let memory = Memory::map(3 * ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 3, ALIGNMENT).unwrap();
        let fd = ring.ring.as_raw_fd();
        let bounce = ring.mode.bounce_slot_addr(1).unwrap();
        let shared = test_shared(3);
        let (waiting_tx, waiting_rx) = mpsc::channel();
        let owner = shared.clone();
        let waiter = thread::spawn(move || {
            let mut queues = owner.queues.lock();
            waiting_tx.send(()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !queues.broken() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(!owner.work.wait_for(&mut queues, remaining).timed_out());
            }
            assert!(queues.unretired());
        });
        shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(move |report| {
                assert_eq!(report.outcome, Ok(()));
                waiting_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                panic!("completion callback panicked");
            }),
            Instant::now(),
        );
        let resource = Arc::new(());
        let retained = Arc::downgrade(&resource);
        let active = shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(
                Direction::Read,
                ALIGNMENT as u64,
                memory.address() + ALIGNMENT,
                ALIGNMENT,
            )],
            Box::new(move |_| drop(resource)),
            Instant::now(),
        );
        let waiting_jobs = [2, 0].map(|row| {
            let (tx, rx) = mpsc::channel();
            let id = shared.queues.lock().admit(
                Direction::Read,
                [make_chunk(
                    Direction::Read,
                    (row * ALIGNMENT) as u64,
                    memory.address() + row * ALIGNMENT,
                    ALIGNMENT,
                )],
                Box::new(move |report| tx.send(report).unwrap()),
                Instant::now(),
            );
            (JobId(id), rx)
        });
        shared.wake();
        let executor = Executor::with_worker_for_test(shared, move |owner| {
            ring.run_with_submit(owner, |ring| {
                // The last data SQE remains in the SQ.
                const GETEVENTS: u32 = 1;
                let submitted = unsafe {
                    ring.submitter()
                        .enter::<libc::sigset_t>(3, 3, GETEVENTS, None)
                };
                assert_eq!(submitted.as_ref().unwrap(), &3);
                assert_eq!(ring.submission().len(), 1);
                // Withhold the second read's CQE so its slot is still occupied
                // when the first read invokes its callback.
                let completions = ring
                    .completion()
                    .filter(|cqe| cqe.user_data() != 1)
                    .map(|cqe| (cqe.user_data(), cqe.result()))
                    .collect();
                (submitted, completions)
            });
            drop(file);
        });

        waiter.join().unwrap();
        for (id, rx) in waiting_jobs {
            assert!(!executor.job_unretired(id));
            let report = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(report.outcome, Err(IoError::Cancelled));
            assert_eq!(report.rows, [RowOutcome::Skipped]);
        }
        for _ in 0..2 {
            assert!(executor.close(Duration::from_secs(5)).is_err());
        }
        assert!(executor.job_unretired(JobId(active)));
        drop(executor);
        assert!(retained.upgrade().is_some());
        // SAFETY: F_GETFD does not mutate the descriptor. mincore only checks
        // whether the slot's page remains mapped and writes one status byte.
        let mut resident = 0u8;
        unsafe {
            assert!(libc::fcntl(fd, libc::F_GETFD) >= 0);
            assert_eq!(libc::mincore(bounce as *mut _, ALIGNMENT, &mut resident), 0);
        }
    }

    #[test]
    fn callback_panic_after_reaping_a_retry_cancels_it_without_retaining_resources() {
        let scratch = ScratchFile::new("unwind-retry");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 2, ALIGNMENT).unwrap();
        let shared = test_shared(2);
        let weak = Arc::downgrade(&shared);
        shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(|report| {
                assert_eq!(report.outcome, Ok(()));
                panic!("completion callback panic");
            }),
            Instant::now(),
        );
        let (tx, rx) = mpsc::channel();
        let retry = shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(
                Direction::Read,
                ALIGNMENT as u64,
                memory.address() + ALIGNMENT,
                ALIGNMENT,
            )],
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        shared.wake();
        let panic = panic::catch_unwind(AssertUnwindSafe(|| {
            ring.run_with_submit(&shared, |ring| {
                let submitted = ring.submit_and_wait(3);
                let completions = ring
                    .completion()
                    .map(|cqe| {
                        let result = if cqe.user_data() == 1 {
                            -libc::EAGAIN
                        } else {
                            cqe.result()
                        };
                        (cqe.user_data(), result)
                    })
                    .collect();
                (submitted, completions)
            });
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"completion callback panic")
        );
        let report = rx.try_recv().unwrap();
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        assert_eq!(report.rows, [RowOutcome::Skipped]);
        assert!(!shared.queues.lock().job_unretired(retry));
        drop(shared);
        // The ring, bounce slots, and shared owner are retained together.
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn retry_cancellation_panic_retires_a_new_sqe_before_enter() {
        let scratch = ScratchFile::new("unwind-before-enter");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 2, ALIGNMENT).unwrap();
        let shared = test_shared(2);
        let weak = Arc::downgrade(&shared);
        shared.queues.lock().admit(
            Direction::Read,
            [
                make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT),
                make_chunk(
                    Direction::Read,
                    ALIGNMENT as u64,
                    memory.address() + ALIGNMENT,
                    ALIGNMENT,
                ),
            ],
            Box::new(|report| {
                assert_eq!(report.outcome, Err(IoError::Os(libc::EIO)));
                panic!("retry cancellation callback panic");
            }),
            Instant::now(),
        );
        let (tx, rx) = mpsc::channel();
        let unsubmitted = shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        shared.wake();
        let mut enters = 0;
        let panic = panic::catch_unwind(AssertUnwindSafe(|| {
            ring.run_with_submit(&shared, |ring| {
                enters += 1;
                assert_eq!(enters, 1);
                let submitted = ring.submit_and_wait(3);
                let completions = ring
                    .completion()
                    .map(|cqe| {
                        let result = match cqe.user_data() {
                            0 => -libc::EAGAIN,
                            1 => -libc::EIO,
                            _ => cqe.result(),
                        };
                        (cqe.user_data(), result)
                    })
                    .collect();
                (submitted, completions)
            });
        }))
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"retry cancellation callback panic")
        );
        assert_eq!(enters, 1);
        let report = rx.try_recv().unwrap();
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        assert!(report.queued.is_some());
        assert!(!shared.queues.lock().job_unretired(unsubmitted));
        assert_eq!(
            shared.queues.lock().pressure(Instant::now()).inflight_bytes,
            0
        );
        drop(shared);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn transient_enter_error_preserves_sqes_for_the_next_submit() {
        let scratch = ScratchFile::new("enter-retry");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 1, ALIGNMENT).unwrap();
        let shared = test_shared(1);
        let (tx, rx) = mpsc::channel();
        shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        shared.wake();
        let executor = Executor::with_worker_for_test(shared, move |shared| {
            let mut enters = 0;
            ring.run_with_submit(shared, |ring| {
                enters += 1;
                if enters <= 2 {
                    assert_eq!(ring.submission().len(), 2);
                }
                if enters == 1 {
                    return (Err(io::Error::from_raw_os_error(libc::ENOMEM)), Vec::new());
                }
                let submitted = ring.submit_and_wait(1);
                let completions = ring
                    .completion()
                    .map(|cqe| (cqe.user_data(), cqe.result()))
                    .collect();
                (submitted, completions)
            });
            drop(file);
        });
        let report = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(report.outcome, Ok(()));
        assert_eq!(report.rows, [RowOutcome::Ok]);
        executor.close(Duration::from_secs(5)).unwrap();
        assert!(!executor.broken());
    }

    #[test]
    fn stalled_enter_cancels_unconsumed_work_and_close_failure_is_sticky() {
        let scratch = ScratchFile::new("enter-stall");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 1, ALIGNMENT).unwrap();
        let shared = test_shared(1);
        let (tx, rx) = mpsc::channel();
        let id = shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT)],
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        shared.wake();
        let (enter_tx, enter_rx) = mpsc::channel();
        let executor = Executor::with_worker_for_test(shared, move |shared| {
            let mut first = true;
            ring.run_with_submit(shared, |ring| {
                assert_eq!(ring.submission().len(), 2);
                if std::mem::take(&mut first) {
                    enter_tx.send(Instant::now()).unwrap();
                }
                (Err(io::Error::from_raw_os_error(libc::EAGAIN)), Vec::new())
            });
            drop(file);
        });
        let timeout = Duration::from_secs(5);
        let start = enter_rx.recv_timeout(timeout).unwrap();
        assert!(executor.close(timeout).is_err());
        assert!(start.elapsed() >= SUBMIT_STALL_LIMIT);
        assert!(executor.close(timeout).is_err());
        assert!(executor.broken());
        assert!(!executor.job_unretired(JobId(id)));
        assert_eq!(rx.try_recv().unwrap().outcome, Err(IoError::Cancelled));
    }

    #[test]
    fn cancelled_retry_callback_can_query_executor_before_an_idle_wait() {
        let scratch = ScratchFile::new("retry-terminal");
        let file = DiskFile::create(&scratch.0, 2 * ALIGNMENT as u64).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let ring = Ring::new_bounce(&file, 2, ALIGNMENT).unwrap();
        let shared = test_shared(2);
        let (start_tx, start_rx) = mpsc::channel();
        let (idle_tx, idle_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let executor = Arc::new(Executor::with_worker_for_test(
            shared.clone(),
            move |owner| {
                start_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                let mut first = true;
                ring.run_with_submit(owner, |ring| {
                    if std::mem::take(&mut first) {
                        let submitted = ring.submit_and_wait(3);
                        assert_eq!(ring.completion().count(), 3);
                        return (
                            submitted,
                            vec![
                                (WAKE_UP, libc::POLLIN.into()),
                                (0, -libc::EAGAIN),
                                (1, -libc::EIO),
                            ],
                        );
                    }
                    idle_tx.send(()).unwrap();
                    // With no other work, this wait has no data CQE to wake it.
                    let _ = resume_rx.recv_timeout(Duration::from_secs(5));
                    (Err(io::Error::from_raw_os_error(libc::EBADF)), Vec::new())
                });
                drop(file);
            },
        ));
        let owner = Arc::downgrade(&executor);
        let (callback, result) = mpsc::channel();
        shared.queues.lock().admit(
            Direction::Read,
            [
                make_chunk(Direction::Read, 0, memory.address(), ALIGNMENT),
                make_chunk(
                    Direction::Read,
                    ALIGNMENT as u64,
                    memory.address() + ALIGNMENT,
                    ALIGNMENT,
                ),
            ],
            Box::new(move |report| {
                let executor = owner.upgrade().unwrap();
                callback
                    .send((report, executor.pressure(), executor.stats()))
                    .unwrap();
            }),
            Instant::now(),
        );
        shared.wake();
        start_tx.send(()).unwrap();
        idle_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let (report, pressure, stats) = result.try_recv().unwrap();
        resume_tx.send(()).unwrap();
        assert!(executor.close(Duration::from_secs(5)).is_err());
        assert_eq!(report.outcome, Err(IoError::Os(libc::EIO)));
        assert_eq!(pressure.jobs, 0);
        assert_eq!(pressure.inflight_bytes, 0);
        assert_eq!(stats.failed_jobs, 1);
        assert!(matches!(
            result.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn breakdown_retires_never_submitted_sqes_and_ready_cqes() {
        for (consumed, deliver_cqe) in [(false, false), (true, false), (true, true)] {
            let scratch = ScratchFile::new(&format!("breakdown-{consumed}-{deliver_cqe}"));
            let file = DiskFile::create(&scratch.0, 2 * ALIGNMENT as u64).unwrap();
            let memory = Memory::map(2 * ALIGNMENT).unwrap();
            let ring = Ring::new_bounce(&file, 2, ALIGNMENT).unwrap();
            let shared = test_shared(2);
            let mut jobs = Vec::new();
            for row in 0..2 {
                let (tx, rx) = mpsc::channel();
                let id = shared.queues.lock().admit(
                    Direction::Read,
                    [make_chunk(
                        Direction::Read,
                        (row * ALIGNMENT) as u64,
                        memory.address() + row * ALIGNMENT,
                        ALIGNMENT,
                    )],
                    Box::new(move |report| tx.send(report).unwrap()),
                    Instant::now(),
                );
                jobs.push((id, rx));
            }
            shared.wake();
            ring.run_with_submit(&shared, |ring| {
                assert_eq!(ring.submission().len(), 3);
                let mut completions = Vec::new();
                if consumed {
                    // Submit only the wakeup and first read. The second read
                    // remains in the real SQ when the injected enter fails.
                    const GETEVENTS: u32 = 1;
                    let submitted = unsafe {
                        ring.submitter()
                            .enter::<libc::sigset_t>(2, 2, GETEVENTS, None)
                    };
                    assert_eq!(submitted.unwrap(), 2);
                    assert_eq!(ring.submission().len(), 1);
                    if deliver_cqe {
                        completions
                            .extend(ring.completion().map(|cqe| (cqe.user_data(), cqe.result())));
                        assert_eq!(completions.len(), 2);
                    }
                }
                (Err(io::Error::from_raw_os_error(libc::EBADF)), completions)
            });
            let queues = shared.queues.lock();
            assert!(queues.broken());
            let (first_id, first_rx) = &jobs[0];
            assert_eq!(queues.unretired(), consumed && !deliver_cqe);
            assert_eq!(queues.job_unretired(*first_id), consumed && !deliver_cqe);
            assert_eq!(
                jobs[1].1.try_recv().unwrap().outcome,
                Err(IoError::Cancelled)
            );
            if deliver_cqe {
                assert_eq!(first_rx.try_recv().unwrap().outcome, Ok(()));
            } else if consumed {
                assert!(matches!(
                    first_rx.try_recv(),
                    Err(mpsc::TryRecvError::Empty)
                ));
            } else {
                assert_eq!(
                    first_rx.try_recv().unwrap().outcome,
                    Err(IoError::Cancelled)
                );
            }
        }
    }

    #[test]
    fn register_buffers_efault_falls_back_to_bounce_pool_and_round_trips() {
        let scratch = ScratchFile::new("efault-and-rt");
        let file = DiskFile::create(&scratch.0, 16 * ALIGNMENT as u64).unwrap();
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                ALIGNMENT,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let pieces = Pieces::from_raw_for_test(vec![(ptr as usize, ptr as usize + ALIGNMENT)]);
        let ring = Ring::new(&file, &pieces, 4, 2 * ALIGNMENT).expect("EFAULT fallback to bounce");
        assert!(ring.mode.is_bounce());
        drop(ring);
        unsafe {
            libc::munmap(ptr, ALIGNMENT);
        }

        // Non-EFAULT register_buffers failures (e.g. empty buffer list -> EINVAL)
        // must propagate explicitly rather than silently falling back.
        let empty_pieces = Pieces::from_raw_for_test(Vec::new());
        let err = match Ring::new(&file, &empty_pieces, 4, 2 * ALIGNMENT) {
            Ok(_) => panic!("expected register_buffers error for empty pieces"),
            Err(err) => err,
        };
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));

        let ring = Ring::new_bounce(&file, 4, 2 * ALIGNMENT).unwrap();
        let mut mem = Memory::map(4 * ALIGNMENT).unwrap();
        let payload: Vec<u8> = (0..2 * ALIGNMENT)
            .map(|i| (i as u8).wrapping_mul(17).wrapping_add(5))
            .collect();
        mem.write_at(0, &payload);
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 4,
                write_depth: 2,
            },
            Some(new_eventfd().unwrap()),
        ));
        let ws = shared.clone();
        let worker = thread::spawn(move || ring.run(&ws));

        let (tx, rx) = mpsc::channel();
        {
            let mut q = shared.queues.lock();
            q.admit(
                Direction::Write,
                [
                    make_chunk(Direction::Write, 0, mem.address(), ALIGNMENT),
                    make_chunk(
                        Direction::Write,
                        ALIGNMENT as u64,
                        mem.address() + ALIGNMENT,
                        ALIGNMENT,
                    ),
                ],
                Box::new(move |r: JobReport| tx.send(r.outcome).unwrap()),
                Instant::now(),
            );
            q.release_write();
            q.release_write();
        }
        shared.wake();
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Ok(()),
            "bounce write"
        );

        let (tx, rx) = mpsc::channel();
        shared.queues.lock().admit(
            Direction::Read,
            [make_chunk(
                Direction::Read,
                0,
                mem.address() + 2 * ALIGNMENT,
                2 * ALIGNMENT,
            )],
            Box::new(move |r: JobReport| tx.send(r.outcome).unwrap()),
            Instant::now(),
        );
        shared.wake();
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Ok(()),
            "bounce read"
        );
        let mut actual = vec![0u8; 2 * ALIGNMENT];
        mem.read_at(2 * ALIGNMENT, &mut actual);
        assert_eq!(actual, payload, "bounce payload");
        let _ = shared.queues.lock().close();
        shared.wake();
        worker.join().unwrap();
    }
}
