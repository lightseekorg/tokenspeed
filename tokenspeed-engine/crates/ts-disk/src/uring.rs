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

//! The io_uring backend: one thread owns a ring with per-piece buffer routes,
//! keeps up to `depth` requests in flight, and waits in the kernel for the
//! next completion. A one-shot poll of the executor's eventfd lets new work
//! wake the thread like a completion does. The ring uses an ordinary file
//! descriptor. The dedicated worker submits requests itself.

use std::{
    collections::VecDeque,
    io,
    os::fd::{AsRawFd, RawFd},
};

use io_uring::{opcode, squeue, types, IoUring};

use crate::{
    dispatch::{self, Chunk, Shared},
    executor::{Direction, IoError, Pieces, PIECE_BYTES},
    file::{DiskFile, ALIGNMENT},
    memory::{is_range_mapped, Memory},
};

/// The user data of the eventfd poll; data requests use their slot index.
const WAKE_UP: u64 = u64::MAX;

/// Upper bound on transient `EINTR`/`EAGAIN` retries per chunk so a broken
/// device cannot livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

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
    route: PieceRoute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceRoute {
    Fixed(u16),
    DirectUnfixed,
    BounceFixed(u16),
    BounceUnfixed,
}

impl PieceRoute {
    fn bounced(self) -> bool {
        matches!(self, Self::BounceFixed(_) | Self::BounceUnfixed)
    }

    fn fixed_index(self) -> Option<u16> {
        match self {
            Self::Fixed(index) | Self::BounceFixed(index) => Some(index),
            Self::DirectUnfixed | Self::BounceUnfixed => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PieceProbe {
    FirstPage,
    ConfirmedDirect,
    Unprobed,
    NeedsBounce,
}

impl PieceProbe {
    fn fixed_candidate(self) -> bool {
        matches!(self, Self::FirstPage | Self::ConfirmedDirect)
    }
}

#[derive(Clone, Copy)]
struct FixedCandidate {
    // None denotes the shared bounce pool, which takes the last fixed index.
    piece_index: Option<usize>,
    buffer: libc::iovec,
}

struct Buffers {
    piece_routes: Vec<PieceRoute>,
    bounce_pool: Option<Memory>,
    bounce_route: PieceRoute,
    registered_fixed: bool,
}

impl Buffers {
    fn register(
        buffers: &[libc::iovec],
        depth: usize,
        max_io_bytes: usize,
        mut register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut register = |iovecs: &[libc::iovec]| retry_eintr(|| register(iovecs));
        let unregister = || retry_eintr(&mut unregister);
        match register(buffers) {
            Ok(()) => {
                let piece_routes = (0..buffers.len())
                    .map(|index| PieceRoute::Fixed(u16::try_from(index).expect("pieces fit u16")))
                    .collect();
                tracing::info!(
                    fixed = buffers.len(),
                    direct_unfixed = 0,
                    bounce_fixed = 0,
                    bounce_unfixed = 0,
                    "io_uring buffer routes"
                );
                Ok(Self {
                    piece_routes,
                    bounce_pool: None,
                    bounce_route: PieceRoute::BounceUnfixed,
                    registered_fixed: true,
                })
            }
            Err(error)
                if error.raw_os_error() == Some(libc::EFAULT)
                    || is_unfixed_fallback_errno(error.raw_os_error()) =>
            {
                Self::register_per_piece(buffers, depth, max_io_bytes, error, register, unregister)
            }
            Err(error) => Err(error),
        }
    }

    fn register_per_piece(
        buffers: &[libc::iovec],
        depth: usize,
        max_io_bytes: usize,
        error: io::Error,
        mut register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut probes = buffers
            .iter()
            .map(|&buffer| probe_piece(buffer, ALIGNMENT, &mut register, &mut unregister))
            .collect::<io::Result<Vec<_>>>()?;
        let mut bounce_pool = None;
        let mut full_probed = false;
        let mut fixed = loop {
            let mut candidates: Vec<_> = buffers
                .iter()
                .zip(&probes)
                .enumerate()
                .filter_map(|(piece_index, (&buffer, probe))| {
                    probe.fixed_candidate().then_some(FixedCandidate {
                        piece_index: Some(piece_index),
                        buffer,
                    })
                })
                .collect();
            if bounce_pool.is_none() && probes.contains(&PieceProbe::NeedsBounce) {
                bounce_pool = Some(map_bounce_pool(depth, max_io_bytes)?);
            }
            // io_uring limits a fixed iovec to 1 GiB. Larger pools can still
            // serve ordinary reads and writes.
            let bounce_buffer = bounce_pool
                .as_ref()
                .filter(|pool| pool.size() <= PIECE_BYTES)
                .map(|pool| FixedCandidate {
                    piece_index: None,
                    buffer: libc::iovec {
                        iov_base: pool.address() as *mut libc::c_void,
                        iov_len: pool.size(),
                    },
                });
            let skip_full_registration = candidates.len() == buffers.len()
                && bounce_buffer.is_none()
                && is_unfixed_fallback_errno(error.raw_os_error());
            candidates.extend(bounce_buffer);
            match register_candidates(
                &mut candidates,
                skip_full_registration,
                &mut register,
                &mut unregister,
            ) {
                Ok(count) => {
                    candidates.truncate(count);
                    break candidates;
                }
                Err(error) if error.raw_os_error() == Some(libc::EFAULT) && !full_probed => {
                    // A first-page probe can miss a mapping boundary within a piece.
                    for (&buffer, probe) in buffers.iter().zip(&mut probes) {
                        if *probe == PieceProbe::FirstPage {
                            *probe = probe_piece(
                                buffer,
                                buffer.iov_len,
                                &mut register,
                                &mut unregister,
                            )?;
                        }
                    }
                    full_probed = true;
                }
                Err(error) => return Err(error),
            }
        };

        fixed.sort_unstable_by_key(|candidate| candidate.piece_index.unwrap_or(usize::MAX));
        let mut piece_routes = vec![PieceRoute::DirectUnfixed; buffers.len()];
        let mut bounce_route = PieceRoute::BounceUnfixed;
        for (index, candidate) in fixed.iter().enumerate() {
            let index = u16::try_from(index).expect("pieces fit u16");
            match candidate.piece_index {
                Some(piece_index) => piece_routes[piece_index] = PieceRoute::Fixed(index),
                None => bounce_route = PieceRoute::BounceFixed(index),
            }
        }
        let mut bounce_count = 0;
        for (probe, route) in probes.into_iter().zip(&mut piece_routes) {
            if probe == PieceProbe::NeedsBounce {
                *route = bounce_route;
                bounce_count += 1;
            }
        }
        let bounce_fixed = matches!(bounce_route, PieceRoute::BounceFixed(_));
        let fixed_count = fixed.len() - usize::from(bounce_fixed);
        tracing::warn!(
            %error,
            fixed = fixed_count,
            direct_unfixed = buffers.len() - fixed_count - bounce_count,
            bounce_fixed = if bounce_fixed { bounce_count } else { 0 },
            bounce_unfixed = if bounce_fixed { 0 } else { bounce_count },
            "io_uring buffer routes after bulk registration failed"
        );
        Ok(Self {
            piece_routes,
            bounce_pool,
            bounce_route,
            registered_fixed: !fixed.is_empty(),
        })
    }

    fn demote_to_bounce(
        &mut self,
        piece: u16,
        depth: usize,
        max_io_bytes: usize,
    ) -> io::Result<()> {
        let route = &mut self.piece_routes[usize::from(piece)];
        if route.bounced() {
            return Ok(());
        }
        if self.bounce_pool.is_none() {
            self.bounce_pool = Some(map_bounce_pool(depth, max_io_bytes)?);
        }
        *route = self.bounce_route;
        tracing::warn!(
            piece,
            "io_uring O_DIRECT hit EFAULT; staging piece through bounce buffer"
        );
        Ok(())
    }
}

fn map_bounce_pool(depth: usize, max_io_bytes: usize) -> io::Result<Memory> {
    let bytes = depth
        .checked_mul(max_io_bytes)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    Memory::map(bytes)
}

fn retry_eintr<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match op() {
            Err(error) if error.raw_os_error() == Some(libc::EINTR) => continue,
            result => return result,
        }
    }
}

fn is_unfixed_fallback_errno(errno: Option<i32>) -> bool {
    matches!(
        errno,
        Some(libc::ENOMEM | libc::EINVAL | libc::E2BIG | libc::EPERM | libc::EOPNOTSUPP)
    )
}

/// A first-page probe can detect an obvious EFAULT at low memlock cost.
/// A registration limit or permission error leaves the piece unprobed.
fn probe_piece(
    mut buffer: libc::iovec,
    probe_bytes: usize,
    register: &mut impl FnMut(&[libc::iovec]) -> io::Result<()>,
    unregister: &mut impl FnMut() -> io::Result<()>,
) -> io::Result<PieceProbe> {
    let full_piece = buffer.iov_len <= probe_bytes;
    buffer.iov_len = buffer.iov_len.min(probe_bytes);
    match register(&[buffer]) {
        Ok(()) => {
            unregister()?;
            if full_piece {
                Ok(PieceProbe::ConfirmedDirect)
            } else {
                Ok(PieceProbe::FirstPage)
            }
        }
        Err(error) => match error.raw_os_error() {
            Some(libc::EFAULT) => Ok(PieceProbe::NeedsBounce),
            errno if is_unfixed_fallback_errno(errno) => Ok(PieceProbe::Unprobed),
            _ => Err(error),
        },
    }
}

/// Register all candidates if possible, or keep the largest prefix in size
/// order that the kernel accepts. Return the length of the registered prefix.
///
/// Uses bulk registration and binary search instead of
/// `IORING_RSRC_REGISTER_SPARSE` with `IORING_REGISTER_BUFFERS_UPDATE` so
/// production Linux 5.10 kernels (which predate sparse fixed-buffer
/// registration added in Linux 5.19) remain supported.
fn register_candidates(
    candidates: &mut [FixedCandidate],
    skip_full_registration: bool,
    register: &mut impl FnMut(&[libc::iovec]) -> io::Result<()>,
    unregister: &mut impl FnMut() -> io::Result<()>,
) -> io::Result<usize> {
    if candidates.is_empty() {
        return Ok(0);
    }
    let mut try_register = |selected: &[FixedCandidate]| {
        let mut canonical = selected.to_vec();
        canonical.sort_unstable_by_key(|candidate| candidate.piece_index.unwrap_or(usize::MAX));
        let buffers: Vec<_> = canonical.iter().map(|candidate| candidate.buffer).collect();
        register(&buffers)
    };
    if !skip_full_registration {
        match try_register(candidates) {
            Ok(()) => return Ok(candidates.len()),
            Err(error) if is_unfixed_fallback_errno(error.raw_os_error()) => {}
            Err(error) => return Err(error),
        }
    }
    candidates.sort_unstable_by_key(|candidate| (candidate.buffer.iov_len, candidate.piece_index));
    let mut lo = 1;
    let mut hi = candidates.len() - 1;
    let mut best = 0;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        match try_register(&candidates[..mid]) {
            Ok(()) if mid == hi => return Ok(mid),
            Ok(()) => {
                best = mid;
                unregister()?;
                lo = mid + 1;
            }
            Err(error) if is_unfixed_fallback_errno(error.raw_os_error()) => hi = mid - 1,
            Err(error) => return Err(error),
        }
    }
    // Memlock pressure may have changed since we released the best trial.
    while best > 0 {
        match try_register(&candidates[..best]) {
            Ok(()) => break,
            Err(error) if is_unfixed_fallback_errno(error.raw_os_error()) => best -= 1,
            Err(error) => return Err(error),
        }
    }
    Ok(best)
}

pub(crate) struct Ring {
    // Drop the ring before its registered bounce pool.
    ring: IoUring,
    fd: RawFd,
    depth: usize,
    max_io_bytes: usize,
    buffers: Buffers,
    r_disabled: bool,
    #[cfg(test)]
    bounce_copies: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    request_range: Option<Box<TestRequestRange>>,
    #[cfg(test)]
    on_completion: Option<Box<TestCompletion>>,
    #[cfg(test)]
    wait: Option<Box<TestWait>>,
    #[cfg(test)]
    completion_batch_size: usize,
    #[cfg(test)]
    injected_completion: Option<(u64, i32)>,
    #[cfg(test)]
    unregister: Option<Box<TestUnregister>>,
}

#[cfg(test)]
type TestRequestRange = dyn FnMut(InFlight, usize, usize) -> (usize, usize) + Send;

#[cfg(test)]
type TestCompletion = dyn FnMut(&Shared, InFlight, i32) + Send;

#[cfg(test)]
type TestWait = dyn FnMut(&IoUring, &mut usize) -> io::Result<usize> + Send;

#[cfg(test)]
type TestUnregister = dyn FnMut(&IoUring) -> io::Result<()> + Send;

struct RingTeardown<'a> {
    ring: Option<Ring>,
    requests: Requests,
    shared: &'a Shared,
    completed: bool,
}

struct Requests {
    free: Vec<usize>,
    slots: Vec<Option<InFlight>>,
    retries: VecDeque<InFlight>,
    to_issue: Vec<InFlight>,
    outcomes: Vec<(Chunk, Result<(), IoError>)>,
}

impl Requests {
    fn break_down(&mut self, shared: &Shared) -> dispatch::Finished {
        // These chunks count as in flight in the queues but have no SQE
        // referencing their memory. Close first so pending attempts cancel.
        let unsubmitted = self
            .retries
            .drain(..)
            .chain(self.to_issue.drain(..))
            .map(|inflight| inflight.chunk);
        shared.break_down(self.outcomes.drain(..), unsubmitted)
    }
}

impl Drop for RingTeardown<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let finished = self.requests.break_down(self.shared);
            dispatch::report(finished);
        }
        let Some(mut ring) = self.ring.take() else {
            return;
        };
        if self.requests.free.len() < ring.depth {
            // Data SQEs may still reference the caller's memory or the bounce
            // pool. Keep the ring and its buffers alive even during unwinding.
            self.shared.mark_unretired();
            std::mem::forget(ring);
            return;
        }
        if ring.buffers.registered_fixed {
            match ring.unregister_buffers() {
                Ok(()) => ring.buffers.registered_fixed = false,
                Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {
                    // ENXIO means the kernel already has no fixed buffers
                    // registered on this ring.
                    ring.buffers.registered_fixed = false;
                }
                Err(error) => {
                    // The kernel may still hold the fixed buffers, including the bounce pool.
                    self.shared.mark_unretired();
                    std::mem::forget(ring);
                    tracing::error!(%error, "unregistering io_uring fixed buffers failed");
                }
            }
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        if self.buffers.registered_fixed {
            let _ = self.unregister_buffers();
            self.buffers.registered_fixed = false;
        }
    }
}

fn bounce_slot_addr(pool: &Option<Memory>, slot: usize, slot_size: usize) -> usize {
    pool.as_ref().expect("bounce routes have a pool").address() + slot * slot_size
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
        Self::with_buffer_registration(file, pieces, depth, max_io_bytes, |ring, iovecs| {
            // SAFETY: the caller keeps its pieces mapped until close succeeds.
            // The ring owns the bounce pool and drops it after tearing down
            // the ring. If data SQEs are still outstanding it keeps both.
            unsafe { ring.submitter().register_buffers(iovecs) }
        })
    }

    fn with_buffer_registration(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        mut register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
    ) -> io::Result<Self> {
        // One entry beyond the data requests for the armed wake-up poll.
        let entries = u32::try_from((depth + 1).next_power_of_two())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let (ring, r_disabled) = build_ring(entries)?;
        let iovecs: Vec<libc::iovec> = pieces
            .iter()
            .map(|(start, end)| libc::iovec {
                iov_base: start as *mut libc::c_void,
                iov_len: end - start,
            })
            .collect();
        let buffers = Buffers::register(
            &iovecs,
            depth,
            max_io_bytes,
            |iovecs| register(&ring, iovecs),
            || ring.submitter().unregister_buffers(),
        )?;
        Ok(Self {
            ring,
            fd: file.raw_fd(),
            depth,
            max_io_bytes,
            buffers,
            r_disabled,
            #[cfg(test)]
            bounce_copies: Default::default(),
            #[cfg(test)]
            request_range: None,
            #[cfg(test)]
            on_completion: None,
            #[cfg(test)]
            wait: None,
            #[cfg(test)]
            completion_batch_size: usize::MAX,
            #[cfg(test)]
            injected_completion: None,
            #[cfg(test)]
            unregister: None,
        })
    }

    fn unregister_buffers(&mut self) -> io::Result<()> {
        #[cfg(test)]
        if let Some(mut unregister) = self.unregister.take() {
            return retry_eintr(|| unregister(&self.ring));
        }
        retry_eintr(|| self.ring.submitter().unregister_buffers())
    }

    pub(crate) fn run(self, shared: &Shared) {
        let depth = self.depth;
        let mut teardown = RingTeardown {
            ring: Some(self),
            requests: Requests {
                free: (0..depth).rev().collect(),
                slots: vec![None; depth],
                retries: VecDeque::with_capacity(depth),
                to_issue: Vec::with_capacity(depth),
                outcomes: Vec::with_capacity(depth),
            },
            shared,
            completed: false,
        };
        let ring = teardown.ring.as_mut().expect("the worker owns its ring");
        if let Err(error) = ring.run_worker(shared, &mut teardown.requests) {
            tracing::error!(%error, "io_uring broke down");
            dispatch::report(teardown.requests.break_down(shared));
        }
        teardown.completed = true;
    }

    fn run_worker(&mut self, shared: &Shared, requests: &mut Requests) -> io::Result<()> {
        if self.r_disabled {
            self.ring.submitter().register_enable_rings()?;
        }
        let eventfd = shared
            .eventfd
            .as_ref()
            .expect("the io_uring backend wakes through an eventfd")
            .as_raw_fd();
        let mut armed = false;
        loop {
            let Requests {
                free,
                slots,
                retries,
                to_issue,
                ..
            } = &mut *requests;
            let sq_space = {
                let submission = self.ring.submission();
                let avail = submission.capacity().saturating_sub(submission.len());
                if armed {
                    avail
                } else {
                    avail.saturating_sub(1)
                }
            };
            let max_issue = free.len().min(sq_space);
            let mut cancelled = Vec::new();
            let stop = {
                let mut queues = shared.queues.lock();
                while to_issue.len() < max_issue {
                    let inflight = match retries.pop_front() {
                        Some(mut inflight) => {
                            if queues.cancelled(inflight.chunk.job) {
                                cancelled.extend(queues.finish(inflight.chunk, Ok(())));
                                continue;
                            }
                            // Another completion may have changed this piece's route.
                            inflight.route =
                                self.buffers.piece_routes[usize::from(inflight.chunk.piece)];
                            inflight
                        }
                        None => match queues.next(shared.limits) {
                            Some(chunk) => InFlight {
                                chunk,
                                done: 0,
                                retries: 0,
                                route: self.buffers.piece_routes[usize::from(chunk.piece)],
                            },
                            None => break,
                        },
                    };
                    to_issue.push(inflight);
                }
                queues.closing()
                    && queues.drained()
                    && retries.is_empty()
                    && to_issue.is_empty()
                    && free.len() == self.depth
            };
            dispatch::report(cancelled);
            if stop {
                return Ok(());
            }
            {
                let mut submission = self.ring.submission();
                if !armed && !submission.is_full() {
                    // POLLIN is level-triggered. A producer that signals
                    // after the queue check still wakes this poll.
                    let poll = opcode::PollAdd::new(types::Fd(eventfd), libc::POLLIN as _)
                        .build()
                        .user_data(WAKE_UP);
                    // SAFETY: Shared owns the fd and the poll has no write buffer.
                    unsafe { submission.push(&poll) }.expect("the ring has room for the wake-up");
                    armed = true;
                }
                for (&inflight, &slot) in to_issue.iter().zip(free.iter().rev()) {
                    let chunk = inflight.chunk;
                    let caller_address = chunk.address + inflight.done;
                    let remaining = chunk.len - inflight.done;
                    let address = if inflight.route.bounced() {
                        let bounce_addr =
                            bounce_slot_addr(&self.buffers.bounce_pool, slot, self.max_io_bytes);
                        assert!(remaining <= self.max_io_bytes);
                        if chunk.direction == Direction::Write {
                            // SAFETY: the caller's piece stays mapped until close.
                            // The destination is this request's bounce slot.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    caller_address as *const u8,
                                    bounce_addr as *mut u8,
                                    remaining,
                                );
                            }
                            #[cfg(test)]
                            self.bounce_copies
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        bounce_addr
                    } else {
                        caller_address
                    };
                    #[cfg(test)]
                    let (address, remaining) = match &mut self.request_range {
                        Some(range) => range(inflight, address, remaining),
                        None => (address, remaining),
                    };
                    let req = request(self.fd, inflight, address, remaining).user_data(slot as u64);
                    // SAFETY: the chunk (or bounce slot) stays mapped; its slot
                    // keeps it until it completes.
                    unsafe { submission.push(&req) }.expect("the ring has an entry for every slot");
                }
            }
            // Without SQPOLL, the kernel can't see these SQEs until we enter.
            // Until then, teardown can retire every chunk staged in to_issue.
            for inflight in to_issue.drain(..) {
                let slot = free.pop().expect("free slot reserved for to_issue");
                slots[slot] = Some(inflight);
            }
            if let Err(error) = self.submit_and_wait() {
                // Interrupted, or the completion queue is full: reap first.
                if !matches!(error.raw_os_error(), Some(libc::EINTR | libc::EBUSY)) {
                    return Err(error);
                }
            }
            let mut completions = self.reap_completions();
            #[cfg(test)]
            completions.extend(self.injected_completion.take());
            let mut wake_error = None;
            completions.retain(|&(user_data, result)| {
                if user_data != WAKE_UP {
                    return true;
                }
                armed = false;
                let wake = if result < 0 {
                    Err(io::Error::from_raw_os_error(-result))
                } else {
                    // Drain before checking the queues again. Producers
                    // update the queues before they signal the fd.
                    drain_eventfd(eventfd)
                };
                if let Err(error) = wake {
                    wake_error.get_or_insert(error);
                }
                false
            });
            if let Some(error) = wake_error {
                self.drain_after_wake_error(shared, requests, completions);
                return Err(error);
            }
            for (user_data, result) in completions {
                let (slot, mut inflight) =
                    self.take_data_completion(shared, requests, user_data, result);
                let outcome = match self.data_outcome(slot, inflight, result) {
                    Err(IoError::Os(libc::EINTR | libc::EAGAIN))
                        if inflight.retries < MAX_TRANSIENT_RETRIES =>
                    {
                        inflight.retries += 1;
                        None
                    }
                    Err(IoError::Os(libc::EFAULT))
                        if inflight.route == PieceRoute::DirectUnfixed
                            && is_range_mapped(inflight.chunk.address, inflight.chunk.len) =>
                    {
                        match self.buffers.demote_to_bounce(
                            inflight.chunk.piece,
                            self.depth,
                            self.max_io_bytes,
                        ) {
                            // The next attempt uses the piece's bounce route.
                            Ok(()) => None,
                            Err(error) => {
                                Some(Err(IoError::Os(error.raw_os_error().unwrap_or(libc::EIO))))
                            }
                        }
                    }
                    Err(IoError::Short { done, .. })
                        if done > inflight.done && (done - inflight.done) % ALIGNMENT == 0 =>
                    {
                        // O_DIRECT can resume after aligned progress.
                        inflight.done = done;
                        inflight.retries = 0;
                        None
                    }
                    outcome => Some(outcome),
                };
                requests.free.push(slot);
                if let Some(outcome) = outcome {
                    requests.outcomes.push((inflight.chunk, outcome));
                } else {
                    requests.retries.push_back(inflight);
                }
            }
            let mut finished = Vec::new();
            if !requests.outcomes.is_empty() {
                let mut queues = shared.queues.lock();
                for (chunk, outcome) in requests.outcomes.drain(..) {
                    finished.extend(queues.finish(chunk, outcome));
                }
            }
            shared.work.notify_all();
            dispatch::report(finished);
        }
    }

    fn drain_after_wake_error(
        &mut self,
        shared: &Shared,
        requests: &mut Requests,
        mut completions: Vec<(u64, i32)>,
    ) {
        // Data already in the ring can complete independently of the wake poll.
        // Leave pending retries for Requests::break_down to cancel.
        while requests.free.len() < self.depth {
            let mut interrupted = false;
            if completions.is_empty() {
                completions = self.reap_completions();
                if completions.is_empty() {
                    if let Err(error) = self.submit_and_wait() {
                        match error.raw_os_error() {
                            Some(libc::EINTR) => interrupted = true,
                            Some(libc::EBUSY) => {}
                            _ => break,
                        }
                    }
                    completions = self.reap_completions();
                }
            }
            let mut reaped_data = false;
            for (user_data, result) in completions.drain(..) {
                if user_data == WAKE_UP {
                    continue;
                }
                let (slot, inflight) =
                    self.take_data_completion(shared, requests, user_data, result);
                let outcome = self.data_outcome(slot, inflight, result);
                requests.outcomes.push((inflight.chunk, outcome));
                requests.free.push(slot);
                reaped_data = true;
            }
            // An interrupted wait can leave data in flight with no CQEs yet.
            if !reaped_data && !interrupted {
                break;
            }
        }
    }

    fn take_data_completion(
        &mut self,
        _shared: &Shared,
        requests: &mut Requests,
        user_data: u64,
        _result: i32,
    ) -> (usize, InFlight) {
        let slot = usize::try_from(user_data).expect("a slot index");
        let inflight = requests.slots[slot]
            .take()
            .expect("a completion of an issued request");
        #[cfg(test)]
        if let Some(on_completion) = &mut self.on_completion {
            on_completion(_shared, inflight, _result);
        }
        (slot, inflight)
    }

    fn data_outcome(
        &mut self,
        slot: usize,
        inflight: InFlight,
        result: i32,
    ) -> Result<(), IoError> {
        let remaining = inflight.chunk.len - inflight.done;
        let n = usize::try_from(result).map_err(|_| IoError::Os(-result))?;
        if n > remaining {
            return Err(IoError::Os(libc::EIO));
        }
        if n != 0 && inflight.route.bounced() && inflight.chunk.direction == Direction::Read {
            let bounce_addr = bounce_slot_addr(&self.buffers.bounce_pool, slot, self.max_io_bytes);
            // SAFETY: the kernel wrote these bytes to this slot, and the caller's
            // piece remains mapped.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bounce_addr as *const u8,
                    (inflight.chunk.address + inflight.done) as *mut u8,
                    n,
                );
            }
            #[cfg(test)]
            self.bounce_copies
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if n != remaining {
            return Err(IoError::Short {
                expected: inflight.chunk.len,
                done: inflight.done + n,
            });
        }
        Ok(())
    }

    fn reap_completions(&mut self) -> Vec<(u64, i32)> {
        let completions = self.ring.completion();
        #[cfg(test)]
        let completions = completions.take(self.completion_batch_size);
        completions
            .map(|completion| (completion.user_data(), completion.result()))
            .collect()
    }

    fn submit_and_wait(&mut self) -> io::Result<usize> {
        #[cfg(test)]
        if let Some(wait) = &mut self.wait {
            return wait(&self.ring, &mut self.completion_batch_size);
        }
        self.ring.submit_and_wait(1)
    }
}

fn drain_eventfd(fd: RawFd) -> io::Result<()> {
    let mut counter = 0u64;
    loop {
        // SAFETY: the worker borrows the eventfd from Shared and the stack
        // counter is a writable eight-byte buffer.
        let read = unsafe {
            libc::read(
                fd,
                (&mut counter as *mut u64).cast(),
                std::mem::size_of::<u64>(),
            )
        };
        if read == std::mem::size_of::<u64>() as isize {
            continue;
        }
        let error = if read < 0 {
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

fn request(fd: RawFd, inflight: InFlight, address: usize, remaining: usize) -> squeue::Entry {
    let chunk = inflight.chunk;
    let len = u32::try_from(remaining).expect("requests are at most 1 GiB");
    let file_offset = chunk.file_offset + inflight.done as u64;
    let fd = types::Fd(fd);
    match (chunk.direction, inflight.route.fixed_index()) {
        (Direction::Read, Some(index)) => {
            opcode::ReadFixed::new(fd, address as *mut u8, len, index)
                .offset(file_offset)
                .ioprio(IOPRIO_READ)
                .build()
        }
        (Direction::Write, Some(index)) => {
            opcode::WriteFixed::new(fd, address as *const u8, len, index)
                .offset(file_offset)
                .ioprio(IOPRIO_WRITE)
                .build()
        }
        (Direction::Read, None) => opcode::Read::new(fd, address as *mut u8, len)
            .offset(file_offset)
            .ioprio(IOPRIO_READ)
            .build(),
        (Direction::Write, None) => opcode::Write::new(fd, address as *const u8, len)
            .offset(file_offset)
            .ioprio(IOPRIO_WRITE)
            .build(),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::{atomic::Ordering, mpsc, Arc},
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::{
        dispatch::Limits,
        executor::{new_eventfd, CloseError, Executor, Io, Job, JobReport, SubmitError},
    };

    const DEPTH: usize = 2;
    const MAX_IO_BYTES: usize = 2 * ALIGNMENT;
    const PIECE_LEN: usize = 5 * ALIGNMENT;

    // memlock is shared across the real registration tests.
    static FIXED_BUFFER_TESTS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    fn has_memlock(mapping_bytes: &[usize]) -> bool {
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let bytes: usize = mapping_bytes
            .iter()
            .map(|bytes| bytes.div_ceil(page_size) * page_size)
            .sum();
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: limit is valid writable storage for getrlimit.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) },
            0
        );
        limit.rlim_cur >= bytes as libc::rlim_t
    }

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

    struct Worker {
        shared: Arc<Shared>,
        thread: Option<thread::JoinHandle<()>>,
    }

    impl Worker {
        fn start(ring: Ring) -> Self {
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: DEPTH,
                    write_depth: 2,
                },
                Some(new_eventfd().unwrap()),
            ));
            let worker_shared = shared.clone();
            let thread = thread::spawn(move || ring.run(&worker_shared));
            Self {
                shared,
                thread: Some(thread),
            }
        }

        fn admit(
            &self,
            direction: Direction,
            chunks: Vec<Chunk>,
            release_writes: bool,
        ) -> (u64, mpsc::Receiver<JobReport>) {
            let (tx, rx) = mpsc::channel();
            let mut queues = self.shared.queues.lock();
            let chunk_count = chunks.len();
            let id = queues.admit(
                direction,
                chunks,
                Box::new(move |report| {
                    let _ = tx.send(report);
                }),
                Instant::now(),
            );
            if direction == Direction::Write && release_writes {
                for _ in 0..chunk_count {
                    queues.release_write();
                }
            }
            drop(queues);
            self.shared.wake();
            (id, rx)
        }

        fn run(&self, pieces: &Pieces, direction: Direction, io: Io) -> Result<(), IoError> {
            let chunks = pieces.split(io, direction, MAX_IO_BYTES).unwrap();
            let (_, rx) = self.admit(direction, chunks, true);
            rx.recv_timeout(Duration::from_secs(10)).unwrap().outcome
        }
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            let finished = self.shared.queues.lock().close();
            dispatch::report(finished);
            self.shared.wake();
            let result = self.thread.take().unwrap().join();
            if !thread::panicking() {
                result.unwrap();
            }
        }
    }

    fn test_iovec(start: usize, len: usize) -> libc::iovec {
        libc::iovec {
            iov_base: start as *mut libc::c_void,
            iov_len: len,
        }
    }

    #[test]
    fn successful_bulk_registration_uses_the_original_indices() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                assert_eq!(iovecs.len(), input.len());
                Ok(())
            },
            || panic!("bulk success leaves the buffers registered"),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::Fixed(0), PieceRoute::Fixed(1)]
        );
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn a_real_efault_leaves_the_other_piece_fixed() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        if !has_memlock(&[2 * page_size, page_size]) {
            return;
        }
        let scratch = ScratchFile::new("partly-read-only-piece");
        let file = DiskFile::create(&scratch.0, (16 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(3 * page_size).unwrap();
        let base = memory.address();
        // The kernel pins fixed buffers for writes, so a read-only page
        // produces EFAULT during registration.
        assert_eq!(
            unsafe {
                libc::mprotect(
                    (base + page_size) as *mut libc::c_void,
                    page_size,
                    libc::PROT_READ,
                )
            },
            0
        );
        let pieces =
            Pieces::new(&[(base, 2 * page_size), (base + 2 * page_size, page_size)]).unwrap();
        let ring = Ring::new(&file, &pieces, 1, ALIGNMENT).unwrap();
        assert_eq!(
            ring.buffers.piece_routes,
            [PieceRoute::BounceFixed(1), PieceRoute::Fixed(0)]
        );
    }

    #[test]
    fn all_efault_pieces_share_one_fixed_bounce_buffer() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs
                    .iter()
                    .any(|iov| input.iter().any(|piece| piece.iov_base == iov.iov_base))
                {
                    Err(io::Error::from_raw_os_error(libc::EFAULT))
                } else {
                    assert_eq!(iovecs.len(), 1);
                    assert_eq!(iovecs[0].iov_len, DEPTH * MAX_IO_BYTES);
                    Ok(())
                }
            },
            || panic!("there are no successful probes to unregister"),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::BounceFixed(0), PieceRoute::BounceFixed(0)]
        );
    }

    #[test]
    fn oversized_bounce_pool_skips_registration_when_no_pieces_can_be_fixed() {
        let input = [test_iovec(ALIGNMENT, ALIGNMENT)];
        let slot_size = PIECE_BYTES / 2 + ALIGNMENT;
        let buffers = Buffers::register(
            &input,
            DEPTH,
            slot_size,
            |iovecs| {
                assert_eq!(iovecs.len(), 1);
                assert_eq!(iovecs[0].iov_base, input[0].iov_base);
                Err(io::Error::from_raw_os_error(libc::EFAULT))
            },
            || panic!("all registrations failed"),
        )
        .unwrap();
        assert_eq!(buffers.piece_routes, [PieceRoute::BounceUnfixed]);
        assert_eq!(buffers.bounce_pool.unwrap().size(), DEPTH * slot_size);
    }

    #[test]
    fn combined_efault_only_reprobes_the_partially_checked_piece() {
        let small = test_iovec(ALIGNMENT, ALIGNMENT);
        let large = test_iovec(8 * ALIGNMENT, PIECE_LEN);
        let mut small_probed = false;
        let buffers = Buffers::register(
            &[small, large],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs.len() == 1 && iovecs[0].iov_base == small.iov_base {
                    assert!(!small_probed);
                    small_probed = true;
                    return Ok(());
                }
                if iovecs
                    .iter()
                    .any(|iov| iov.iov_base == large.iov_base && iov.iov_len > ALIGNMENT)
                {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::Fixed(0), PieceRoute::BounceFixed(1)]
        );
    }

    #[test]
    fn one_page_memlock_failure_still_allows_direct_unfixed_io() {
        let input = [test_iovec(ALIGNMENT, PIECE_LEN)];
        let mut registrations = 0;
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                let expected_len = if registrations == 0 {
                    PIECE_LEN
                } else {
                    ALIGNMENT
                };
                assert_eq!(iovecs[0].iov_base, input[0].iov_base);
                assert_eq!(iovecs[0].iov_len, expected_len);
                registrations += 1;
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            },
            || panic!("the probe failed"),
        )
        .unwrap();
        assert_eq!(
            registrations, 2,
            "no repeat of the failed bulk registration"
        );
        assert_eq!(buffers.piece_routes, [PieceRoute::DirectUnfixed]);
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn registration_limits_and_permission_errors_allow_unfixed_io() {
        let direct = test_iovec(ALIGNMENT, PIECE_LEN);
        let bounced = test_iovec(8 * ALIGNMENT, PIECE_LEN);
        for errno in [libc::EPERM, libc::EINVAL, libc::E2BIG, libc::EOPNOTSUPP] {
            let buffers = Buffers::register(
                &[direct, bounced],
                DEPTH,
                MAX_IO_BYTES,
                |iovecs| {
                    let code = match iovecs {
                        [iovec] if iovec.iov_base == bounced.iov_base => libc::EFAULT,
                        [iovec] if iovec.iov_base != direct.iov_base => libc::EPERM,
                        _ => errno,
                    };
                    Err(io::Error::from_raw_os_error(code))
                },
                || panic!("all registrations failed"),
            )
            .unwrap();
            assert_eq!(
                buffers.piece_routes,
                [PieceRoute::DirectUnfixed, PieceRoute::BounceUnfixed]
            );
            assert_eq!(buffers.bounce_pool.unwrap().size(), DEPTH * MAX_IO_BYTES);
            assert!(!buffers.registered_fixed);
        }
    }

    #[test]
    fn memlock_subset_keeps_the_smaller_piece_in_either_order() {
        let small = test_iovec(ALIGNMENT, 2 * ALIGNMENT);
        let large = test_iovec(8 * ALIGNMENT, PIECE_LEN);
        for (input, expected) in [
            (
                [small, large],
                [PieceRoute::Fixed(0), PieceRoute::DirectUnfixed],
            ),
            (
                [large, small],
                [PieceRoute::DirectUnfixed, PieceRoute::Fixed(0)],
            ),
        ] {
            let buffers = Buffers::register(
                &input,
                DEPTH,
                MAX_IO_BYTES,
                |iovecs| {
                    let bytes: usize = iovecs.iter().map(|iov| iov.iov_len).sum();
                    if bytes > small.iov_len {
                        Err(io::Error::from_raw_os_error(libc::ENOMEM))
                    } else {
                        Ok(())
                    }
                },
                || Ok(()),
            )
            .unwrap();
            assert_eq!(buffers.piece_routes, expected);
            assert!(buffers.registered_fixed);
            assert!(buffers.bounce_pool.is_none());
        }
    }

    #[test]
    fn memlock_subset_assigns_fixed_indices_in_piece_order() {
        let input = [6, 3, 5, 2].map(|pages| test_iovec(pages * 8 * ALIGNMENT, pages * ALIGNMENT));
        let registered = std::cell::RefCell::new(Vec::new());
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                let bytes: usize = iovecs.iter().map(|iov| iov.iov_len).sum();
                if bytes > 5 * ALIGNMENT {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                registered
                    .borrow_mut()
                    .extend(iovecs.iter().map(|iov| iov.iov_base));
                Ok(())
            },
            || {
                registered.borrow_mut().clear();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [
                PieceRoute::DirectUnfixed,
                PieceRoute::Fixed(0),
                PieceRoute::DirectUnfixed,
                PieceRoute::Fixed(1)
            ]
        );
        assert_eq!(
            registered.into_inner(),
            [input[1].iov_base, input[3].iov_base]
        );
        assert!(buffers.registered_fixed);
    }

    #[test]
    fn memlock_subset_prioritizes_the_bounce_pool_when_sizes_tie() {
        let bounce_bytes = DEPTH * MAX_IO_BYTES;
        let input = [
            test_iovec(ALIGNMENT, bounce_bytes),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs.iter().any(|iov| iov.iov_base == input[1].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                let bytes: usize = iovecs.iter().map(|iov| iov.iov_len).sum();
                if bytes > bounce_bytes {
                    Err(io::Error::from_raw_os_error(libc::ENOMEM))
                } else {
                    Ok(())
                }
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::DirectUnfixed, PieceRoute::BounceFixed(0)]
        );
        assert!(buffers.registered_fixed);
    }

    #[test]
    fn unexpected_errors_propagate_at_each_registration_stage() {
        fn check(results: &[Option<i32>], unregister_errno: Option<i32>, expected: i32) {
            let input = [
                test_iovec(ALIGNMENT, PIECE_LEN),
                test_iovec(8 * ALIGNMENT, PIECE_LEN),
            ];
            let mut results = results.iter().copied();
            let errno_result = |errno: Option<i32>| {
                errno.map_or(Ok(()), |code| Err(io::Error::from_raw_os_error(code)))
            };
            let result = Buffers::register(
                &input,
                DEPTH,
                MAX_IO_BYTES,
                |_| errno_result(results.next().expect("registration result")),
                || errno_result(unregister_errno),
            );
            assert_eq!(result.err().unwrap().raw_os_error(), Some(expected));
        }
        check(&[Some(libc::EBADF)], None, libc::EBADF);
        check(&[Some(libc::EFAULT), Some(libc::EBADF)], None, libc::EBADF);
        check(
            &[Some(libc::ENOMEM), None],
            Some(libc::ENOMEM),
            libc::ENOMEM,
        );
        // An unexpected error from the full-piece probe after combined EFAULT.
        check(
            &[
                Some(libc::EFAULT),
                None,
                Some(libc::EFAULT),
                Some(libc::EFAULT),
                Some(libc::EBADF),
            ],
            None,
            libc::EBADF,
        );
        check(
            &[
                Some(libc::EFAULT),
                None,
                Some(libc::EFAULT),
                Some(libc::ENOMEM),
                Some(libc::EBADF),
            ],
            None,
            libc::EBADF,
        );
    }

    fn round_trip(
        worker: &Worker,
        pieces: &Pieces,
        memory: &mut Memory,
        file_offset: u64,
        seed: u8,
    ) -> Vec<u8> {
        let payload: Vec<u8> = (0..memory.size())
            .map(|i| {
                seed.wrapping_add((i as u8).wrapping_mul(17))
                    .wrapping_add((i / ALIGNMENT) as u8)
            })
            .collect();
        let io = Io {
            file_offset,
            address: memory.address(),
            len: payload.len(),
        };
        memory.write_at(0, &payload);
        assert_eq!(worker.run(pieces, Direction::Write, io), Ok(()));
        memory.write_at(0, &vec![0; io.len]);
        assert_eq!(worker.run(pieces, Direction::Read, io), Ok(()));
        let mut actual = vec![0; io.len];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
        payload
    }

    fn mixed_round_trip(name: &str, direct: PieceRoute, bounced: PieceRoute, mixed_mapping: bool) {
        let fixed = direct.fixed_index().is_some() || bounced.fixed_index().is_some();
        let _fixed = FIXED_BUFFER_TESTS.lock();
        if fixed && !has_memlock(&[PIECE_LEN, DEPTH * MAX_IO_BYTES]) {
            return;
        }
        let scratch = ScratchFile::new(name);
        let file = DiskFile::create(&scratch.0, (2 * PIECE_LEN) as u64).unwrap();
        let mut staging = Memory::map(PIECE_LEN).unwrap();
        let mut host = Memory::map(PIECE_LEN).unwrap();
        let pieces = Pieces::new(&[
            (staging.address(), staging.size()),
            (host.address(), host.size()),
        ])
        .unwrap();
        let ring =
            Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |ring, iovecs| {
                if iovecs.iter().any(|iov| {
                    iov.iov_base as usize == host.address()
                        && (!mixed_mapping || iov.iov_len > ALIGNMENT)
                }) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                if !fixed
                    || (matches!(direct, PieceRoute::DirectUnfixed) && iovecs.len() == 2)
                    || (matches!(bounced, PieceRoute::BounceUnfixed)
                        && iovecs[0].iov_len == DEPTH * MAX_IO_BYTES)
                {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                // SAFETY: the two mappings outlive the worker. The ring owns
                // its bounce pool and drops it after tearing down the ring.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        for (index, (start, _)) in pieces.iter().enumerate() {
            let expected = if start == staging.address() {
                direct
            } else {
                bounced
            };
            assert_eq!(ring.buffers.piece_routes[index], expected);
        }
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let direct_payload = round_trip(&worker, &pieces, &mut staging, 0, 9);
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        let bounced_payload = round_trip(&worker, &pieces, &mut host, PIECE_LEN as u64, 57);
        let chunk_count = PIECE_LEN.div_ceil(MAX_IO_BYTES);
        assert_eq!(copies.load(Ordering::Relaxed), 2 * chunk_count);
        let disk = std::fs::read(&scratch.0).unwrap();
        assert_eq!(&disk[..PIECE_LEN], direct_payload);
        assert_eq!(&disk[PIECE_LEN..], bounced_payload);

        // A partial read followed by EOF must leave the unread suffix intact
        // and copy only the completed prefix from the bounce slot.
        let short_offset = PIECE_LEN + ALIGNMENT;
        assert_eq!(
            unsafe { libc::ftruncate(file.raw_fd(), short_offset as libc::off_t) },
            0
        );
        let sentinel = 0xea;
        host.write_at(0, &vec![sentinel; MAX_IO_BYTES]);
        assert_eq!(
            worker.run(
                &pieces,
                Direction::Read,
                Io {
                    file_offset: PIECE_LEN as u64,
                    address: host.address(),
                    len: MAX_IO_BYTES,
                }
            ),
            Err(IoError::Short {
                expected: MAX_IO_BYTES,
                done: ALIGNMENT
            })
        );
        let mut actual = vec![0; MAX_IO_BYTES];
        host.read_at(0, &mut actual);
        assert_eq!(&actual[..ALIGNMENT], &bounced_payload[..ALIGNMENT]);
        assert!(actual[ALIGNMENT..].iter().all(|&b| b == sentinel));
        assert_eq!(copies.load(Ordering::Relaxed), 2 * chunk_count + 1);
    }

    #[test]
    fn mixed_fixed_pieces_copy_only_for_bounced_io() {
        mixed_round_trip(
            "mixed-fixed",
            PieceRoute::Fixed(0),
            PieceRoute::BounceFixed(1),
            false,
        );
    }

    #[test]
    fn a_mixed_mapping_bounces_only_the_piece_with_a_later_efault() {
        mixed_round_trip(
            "mixed-mapping",
            PieceRoute::Fixed(0),
            PieceRoute::BounceFixed(1),
            true,
        );
    }

    #[test]
    fn mixed_unfixed_pieces_copy_only_for_bounced_io() {
        mixed_round_trip(
            "mixed-unfixed",
            PieceRoute::DirectUnfixed,
            PieceRoute::BounceUnfixed,
            false,
        );
    }

    #[test]
    fn bounce_pool_can_be_fixed_when_the_combined_buffers_exceed_memlock() {
        mixed_round_trip(
            "bounce-only-fixed",
            PieceRoute::DirectUnfixed,
            PieceRoute::BounceFixed(0),
            false,
        );
    }

    #[test]
    fn real_memlock_subset_uses_fixed_and_unfixed_io_in_either_order() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        if !has_memlock(&[page_size]) {
            return;
        }
        struct RestoreMemlock(libc::rlimit);
        impl Drop for RestoreMemlock {
            fn drop(&mut self) {
                // SAFETY: restore the original soft limit with the hard limit unchanged.
                assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &self.0) }, 0);
            }
        }
        let mut original = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: original is valid writable storage for getrlimit.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut original) },
            0
        );
        let _restore = RestoreMemlock(original);
        let limit = libc::rlimit {
            rlim_cur: page_size as libc::rlim_t,
            rlim_max: original.rlim_max,
        };
        // SAFETY: set only the soft limit while holding the fixed registration test lock.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) }, 0);

        let scratch = ScratchFile::new("memlock-subset");
        let file = DiskFile::create(&scratch.0, (3 * page_size) as u64).unwrap();
        for (sizes, expected) in [
            (
                [page_size, 2 * page_size],
                [PieceRoute::Fixed(0), PieceRoute::DirectUnfixed],
            ),
            (
                [2 * page_size, page_size],
                [PieceRoute::DirectUnfixed, PieceRoute::Fixed(0)],
            ),
        ] {
            let mut memory = Memory::map(3 * page_size).unwrap();
            let pieces = Pieces::new(&[
                (memory.address(), sizes[0]),
                (memory.address() + sizes[0], sizes[1]),
            ])
            .unwrap();
            let ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
            assert_eq!(ring.buffers.piece_routes, expected);
            let copies = ring.bounce_copies.clone();
            let worker = Worker::start(ring);
            for (offset, len, fill) in [(0, sizes[0], 0x2b), (sizes[0], sizes[1], 0x7d)] {
                let io = Io {
                    file_offset: offset as u64,
                    address: memory.address() + offset,
                    len,
                };
                let payload = vec![fill; len];
                memory.write_at(offset, &payload);
                assert_eq!(worker.run(&pieces, Direction::Write, io), Ok(()));
                memory.write_at(offset, &vec![0; len]);
                assert_eq!(worker.run(&pieces, Direction::Read, io), Ok(()));
                let mut actual = vec![0; len];
                memory.read_at(offset, &mut actual);
                assert_eq!(actual, payload);
            }
            assert_eq!(copies.load(Ordering::Relaxed), 0);
        }
    }

    fn unprobed_round_trip(name: &str, full_probe: bool) {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        if full_probe && !has_memlock(&[PIECE_LEN]) {
            return;
        }
        let scratch = ScratchFile::new(name);
        let file = DiskFile::create(&scratch.0, (PIECE_LEN + MAX_IO_BYTES) as u64).unwrap();
        let mut dram = Memory::map(PIECE_LEN).unwrap();
        let mut host = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces =
            Pieces::new(&[(dram.address(), dram.size()), (host.address(), host.size())]).unwrap();
        let host_piece = pieces
            .iter()
            .position(|(start, _)| start == host.address())
            .unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |ring, iovecs| {
                if !full_probe {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                if iovecs
                    .iter()
                    .any(|iov| iov.iov_base as usize == host.address() && iov.iov_len > ALIGNMENT)
                {
                    let errno = if iovecs.len() == 1 {
                        libc::ENOMEM
                    } else {
                        libc::EFAULT
                    };
                    return Err(io::Error::from_raw_os_error(errno));
                }
                // SAFETY: both test mappings outlive the worker.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        assert_eq!(
            ring.buffers.piece_routes[host_piece],
            PieceRoute::DirectUnfixed
        );
        assert_eq!(
            ring.buffers.piece_routes[1 - host_piece],
            if full_probe {
                PieceRoute::Fixed(0)
            } else {
                PieceRoute::DirectUnfixed
            }
        );
        assert!(ring.buffers.bounce_pool.is_none());
        let mut fault_submitted = false;
        ring.request_range = Some(Box::new(move |inflight, address, remaining| {
            if usize::from(inflight.chunk.piece) != host_piece || inflight.route.bounced() {
                return (address, remaining);
            }
            assert_eq!(inflight.chunk.direction, Direction::Write);
            assert!(!fault_submitted, "later requests must bounce");
            // Make aligned progress, then force a real CQE EFAULT on the suffix.
            if inflight.done == 0 {
                (address, ALIGNMENT)
            } else {
                fault_submitted = true;
                (0, remaining)
            }
        }));
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let dram_payload = round_trip(&worker, &pieces, &mut dram, 0, 29);
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        let host_payload = round_trip(&worker, &pieces, &mut host, PIECE_LEN as u64, 71);
        assert_eq!(copies.load(Ordering::Relaxed), 2);
        assert_eq!(round_trip(&worker, &pieces, &mut dram, 0, 29), dram_payload);
        assert_eq!(copies.load(Ordering::Relaxed), 2);
        let disk = std::fs::read(&scratch.0).unwrap();
        assert_eq!(&disk[..PIECE_LEN], dram_payload);
        assert_eq!(&disk[PIECE_LEN..], host_payload);
    }

    #[test]
    fn first_page_enomem_leaves_a_direct_efault_eligible_for_bounce() {
        unprobed_round_trip("first-page-enomem", false);
    }

    #[test]
    fn full_piece_enomem_leaves_a_direct_efault_eligible_for_bounce() {
        unprobed_round_trip("full-piece-enomem", true);
    }

    fn unfixed_ring(file: &DiskFile, pieces: &Pieces, bounce: bool) -> Ring {
        Ring::with_buffer_registration(file, pieces, DEPTH, MAX_IO_BYTES, |_, iovecs| {
            let is_caller = |iov: &libc::iovec| {
                pieces
                    .iter()
                    .any(|(start, _)| start == iov.iov_base as usize)
            };
            let errno = if bounce && iovecs.iter().any(is_caller) {
                libc::EFAULT
            } else {
                libc::ENOMEM
            };
            Err(io::Error::from_raw_os_error(errno))
        })
        .unwrap()
    }

    fn ring_executor(file: &DiskFile, pieces: &Pieces) -> (Executor, Arc<Shared>) {
        let shared = Arc::new(Shared::new(
            Limits {
                depth: DEPTH,
                write_depth: DEPTH,
            },
            Some(new_eventfd().unwrap()),
        ));
        let executor = Executor::new(shared.clone(), pieces.clone(), file.size(), MAX_IO_BYTES);
        (executor, shared)
    }

    fn spawn_ring(executor: &Executor, file: DiskFile, ring: Ring) -> std::sync::Weak<DiskFile> {
        let file = Arc::new(file);
        let file_lifetime = Arc::downgrade(&file);
        executor.spawn_ring(file, ring).unwrap();
        file_lifetime
    }

    fn wait_for_breakdown(shared: &Shared) {
        let mut queues = shared.queues.lock();
        while !queues.broken() {
            assert!(!shared
                .work
                .wait_for(&mut queues, Duration::from_secs(10))
                .timed_out());
        }
    }

    fn fail_first_wake(ring: &mut Ring) {
        ring.completion_batch_size = 1;
        ring.injected_completion = Some((WAKE_UP, -libc::EINVAL));
        let mut first_wait = true;
        ring.wait = Some(Box::new(move |ring, _| {
            if std::mem::take(&mut first_wait) {
                // Each test queues work and signals the eventfd before starting the
                // ring. Submit just its first SQE (the ready poll) before the data.
                // SAFETY: there is no SQPOLL, and no signal mask is passed.
                unsafe {
                    ring.submitter()
                        .enter::<()>(1, 1, io_uring::EnterFlags::GETEVENTS.bits(), None)
                }?;
                return ring.submit();
            }
            ring.submit_and_wait(1)
        }));
    }

    fn read_job(address: usize, file_offset: usize, len: usize) -> Job {
        Job {
            direction: Direction::Read,
            ios: vec![Io {
                file_offset: file_offset as u64,
                address,
                len,
            }],
        }
    }

    #[test]
    fn suffix_read_efault_preserves_the_direct_prefix_and_bounces_the_suffix() {
        let scratch = ScratchFile::new("read-suffix-efault");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let mut payload = vec![0x31; ALIGNMENT];
        payload.extend(vec![0x67; ALIGNMENT]);
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            match (inflight.route, inflight.done) {
                (PieceRoute::DirectUnfixed, 0) => (address, ALIGNMENT),
                (PieceRoute::DirectUnfixed, ALIGNMENT) => (0, remaining),
                (PieceRoute::BounceUnfixed, ALIGNMENT) => (address, remaining),
                _ => panic!("unexpected read attempt"),
            }
        }));
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let job = read_job(memory.address(), 0, MAX_IO_BYTES);
        assert_eq!(worker.run(&pieces, job.direction, job.ios[0]), Ok(()));
        let mut actual = vec![0; MAX_IO_BYTES];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
        assert_eq!(copies.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn mid_piece_mapped_efault_after_direct_success_demotes_to_bounce() {
        let scratch = ScratchFile::new("mid-piece-mapped-efault");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let mut memory = Memory::map(2 * ALIGNMENT).unwrap();
        let first_payload = vec![0x42u8; ALIGNMENT];
        let second_payload = vec![0x99u8; ALIGNMENT];
        memory.write_at(0, &first_payload);
        memory.write_at(ALIGNMENT, &second_payload);
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        let mut fault_injected = false;
        ring.request_range = Some(Box::new(move |inflight, address, len| {
            // First chunk succeeds directly; a later chunk on the same piece
            // (e.g. past a mid-piece VMA boundary into device-pinned memory)
            // hits EFAULT on DirectUnfixed and must demote to bounce.
            if inflight.chunk.file_offset == ALIGNMENT as u64 && !inflight.route.bounced() {
                assert!(!std::mem::replace(&mut fault_injected, true));
                (0, len)
            } else {
                (address, len)
            }
        }));
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let first_io = Io {
            file_offset: 0,
            address: memory.address(),
            len: ALIGNMENT,
        };
        let second_io = Io {
            file_offset: ALIGNMENT as u64,
            address: memory.address() + ALIGNMENT,
            len: ALIGNMENT,
        };
        assert_eq!(worker.run(&pieces, Direction::Write, first_io), Ok(()));
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        assert_eq!(worker.run(&pieces, Direction::Write, second_io), Ok(()));
        assert_eq!(copies.load(Ordering::Relaxed), 1);
        let disk = std::fs::read(&scratch.0).unwrap();
        assert_eq!(&disk[..ALIGNMENT], &first_payload);
        assert_eq!(&disk[ALIGNMENT..], &second_payload);
    }

    #[test]
    fn unmapped_efault_after_direct_success_propagates_without_bouncing() {
        let scratch = ScratchFile::new("unmapped-after-direct");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let mut memory = Memory::map(2 * ALIGNMENT).unwrap();
        memory.write_at(0, &vec![0x5au8; ALIGNMENT]);
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let ring = unfixed_ring(&file, &pieces, false);
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let first_io = Io {
            file_offset: 0,
            address: memory.address(),
            len: ALIGNMENT,
        };
        assert_eq!(worker.run(&pieces, Direction::Write, first_io), Ok(()));
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        // Unmap the second page after startup and verify EFAULT propagates
        // without trying to bounce-copy an unmapped address.
        let second_addr = memory.address() + ALIGNMENT;
        // SAFETY: second_addr..second_addr+ALIGNMENT is the second half of `memory`.
        assert_eq!(
            unsafe { libc::munmap(second_addr as *mut libc::c_void, ALIGNMENT) },
            0
        );
        let second_io = Io {
            file_offset: 0,
            address: second_addr,
            len: ALIGNMENT,
        };
        assert_eq!(
            worker.run(&pieces, Direction::Write, second_io),
            Err(IoError::Os(libc::EFAULT))
        );
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        // Leak `memory` so Drop does not double-munmap the second page.
        std::mem::forget(memory);
    }

    #[test]
    fn eintr_during_register_and_unregister_is_retried() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        let mut register_calls = 0usize;
        let mut unregister_calls = 0usize;
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                register_calls += 1;
                // Inject EINTR on bulk registration, first probe, and final registration.
                if matches!(register_calls, 1 | 3 | 6) {
                    return Err(io::Error::from_raw_os_error(libc::EINTR));
                }
                if iovecs.iter().any(|iov| iov.iov_base == input[1].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                Ok(())
            },
            || {
                unregister_calls += 1;
                if unregister_calls == 1 {
                    return Err(io::Error::from_raw_os_error(libc::EINTR));
                }
                Ok(())
            },
        )
        .unwrap();
        assert!(unregister_calls >= 2);
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::Fixed(0), PieceRoute::BounceFixed(1)]
        );
        assert!(buffers.registered_fixed);
    }

    #[test]
    fn teardown_unregister_retries_eintr_and_accepts_enxio() {
        for first_err in [libc::EINTR, libc::ENXIO] {
            let scratch = ScratchFile::new(&format!("teardown-unregister-{first_err}"));
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let memory = Memory::map(ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring =
                Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |_, iovecs| {
                    if iovecs[0].iov_base as usize == memory.address() {
                        return Err(io::Error::from_raw_os_error(libc::EFAULT));
                    }
                    Ok(())
                })
                .unwrap();
            let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
            let mut calls = 0usize;
            ring.unregister = Some(Box::new(move |_| {
                calls += 1;
                if calls == 1 {
                    Err(io::Error::from_raw_os_error(first_err))
                } else {
                    Ok(())
                }
            }));
            let (executor, shared) = ring_executor(&file, &pieces);
            let file_lifetime = spawn_ring(&executor, file, ring);

            assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
            assert!(!shared.unretired());
            assert!(ring_lifetime.upgrade().is_none());
            assert!(file_lifetime.upgrade().is_none());
        }
    }

    #[test]
    fn unmapped_first_access_propagates_efault_without_bouncing() {
        let scratch = ScratchFile::new("unmapped-first-access");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        // Bypass startup validation to exercise an unmapped address at CQE retirement.
        let pieces = Pieces::new(&[(0, ALIGNMENT)]).unwrap();
        let ring = unfixed_ring(&file, &pieces, false);
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        assert_eq!(
            worker.run(&pieces, Direction::Write, read_job(0, 0, ALIGNMENT).ios[0]),
            Err(IoError::Os(libc::EFAULT))
        );
        assert_eq!(copies.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn two_inflight_efaults_on_one_piece_both_retry_through_bounce() {
        let scratch = ScratchFile::new("concurrent-efaults");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let mut payload = vec![0x73; ALIGNMENT];
        payload.extend(vec![0xb2; ALIGNMENT]);
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        let (fault_tx, faults) = mpsc::channel();
        ring.on_completion = Some(Box::new(move |_, inflight, result| {
            if inflight.route == PieceRoute::DirectUnfixed {
                assert_eq!(result, -libc::EFAULT);
                fault_tx.send(inflight.chunk.file_offset).unwrap();
            }
        }));
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            let address = if inflight.route.bounced() { address } else { 0 };
            (address, remaining)
        }));
        let (executor, _) = ring_executor(&file, &pieces);
        let (done_tx, done) = mpsc::channel();
        // Queue both jobs before the worker starts so it submits both SQEs
        // before either CQE can change the piece's route.
        for offset in [0, ALIGNMENT] {
            let done_tx = done_tx.clone();
            executor
                .submit(
                    read_job(memory.address() + offset, offset, ALIGNMENT),
                    move |report| {
                        done_tx.send(report.outcome).unwrap();
                    },
                )
                .unwrap();
        }
        spawn_ring(&executor, file, ring);
        for _ in 0..2 {
            assert_eq!(done.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
        }
        assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
        let mut offsets = faults.into_iter().collect::<Vec<_>>();
        offsets.sort_unstable();
        assert_eq!(offsets, [0, ALIGNMENT as u64]);
        let mut actual = vec![0; MAX_IO_BYTES];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
    }

    #[test]
    fn bounce_efault_completes_with_the_original_error() {
        let scratch = ScratchFile::new("bounce-efault");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        std::fs::write(&scratch.0, vec![0x18; ALIGNMENT]).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let mut issued = false;
        ring.request_range = Some(Box::new(move |inflight, _, remaining| {
            assert_eq!(inflight.route, PieceRoute::BounceUnfixed);
            assert!(!std::mem::replace(&mut issued, true));
            (0, remaining)
        }));
        let worker = Worker::start(ring);
        let job = read_job(memory.address(), 0, ALIGNMENT);
        assert_eq!(
            worker.run(&pieces, job.direction, job.ios[0]),
            Err(IoError::Os(libc::EFAULT))
        );
    }

    #[test]
    fn idle_breakdown_unregisters_only_registered_buffers() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("idle-breakdown");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let fixed = has_memlock(&[ALIGNMENT]);
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |ring, iovecs| {
                if iovecs[0].iov_base as usize == memory.address() {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                if !fixed {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                // SAFETY: the ring owns the bounce pool and unregisters it on exit.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let (unregistered_tx, unregistered) = mpsc::channel();
        ring.unregister = Some(Box::new(move |ring| {
            let result = ring.submitter().unregister_buffers();
            unregistered_tx.send(result.is_ok()).unwrap();
            result
        }));
        let mut woke = false;
        ring.wait = Some(Box::new(move |ring, _| {
            if !std::mem::replace(&mut woke, true) {
                return ring.submit_and_wait(1);
            }
            // Leave a real wake poll armed as teardown begins.
            ring.submit()?;
            Err(io::Error::from_raw_os_error(libc::EIO))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        shared.wake();
        spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        if fixed {
            assert!(unregistered.try_recv().unwrap());
        } else {
            assert_eq!(
                unregistered.try_recv(),
                Err(mpsc::TryRecvError::Disconnected)
            );
        }
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
    }

    #[test]
    fn unregister_failure_retains_the_ring_and_bounce_pool() {
        let scratch = ScratchFile::new("busy-fixed-buffers");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |_, iovecs| {
                if iovecs[0].iov_base as usize == memory.address() {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                // Simulate a successful bounce pool registration even with zero memlock.
                Ok(())
            })
            .unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.unregister = Some(Box::new(|_| Err(io::Error::from_raw_os_error(libc::EBUSY))));
        let (executor, shared) = ring_executor(&file, &pieces);
        let file_lifetime = spawn_ring(&executor, file, ring);

        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_memory_safe_to_unmap());
        assert!(shared.unretired());
        assert!(ring_lifetime.upgrade().is_some());
        assert!(file_lifetime.upgrade().is_some());
    }

    #[test]
    fn negative_wake_completion_releases_an_idle_ring() {
        let scratch = ScratchFile::new("idle-wake-error");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.injected_completion = Some((WAKE_UP, -libc::EINVAL));
        let (executor, shared) = ring_executor(&file, &pieces);
        shared.wake();
        spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
    }

    #[test]
    fn negative_wake_completion_keeps_the_ring_with_unreaped_data() {
        let scratch = ScratchFile::new("inflight-breakdown");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        // Submit data, but leave its CQE unreaped when the poll fails.
        ring.wait = Some(Box::new(|ring, _| ring.submit()));
        ring.completion_batch_size = 0;
        ring.injected_completion = Some((WAKE_UP, -libc::EIO));
        let (executor, shared) = ring_executor(&file, &pieces);
        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                done_tx.send(report).unwrap();
            })
            .unwrap();
        spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        assert_eq!(
            executor.close(Duration::from_secs(10)),
            Err(CloseError::Unretired)
        );
        assert_eq!(executor.close(Duration::ZERO), Err(CloseError::Unretired));
        assert!(executor.broken());
        assert!(shared.unretired());
        assert_eq!(executor.close_failure(), Some(CloseError::Unretired));
        assert!(matches!(done.try_recv(), Err(mpsc::TryRecvError::Empty)));
        assert!(ring_lifetime.upgrade().is_some());
        std::mem::forget(memory);
    }

    #[test]
    fn wake_error_drains_inflight_data_and_releases_the_ring() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("wake-error-drains-read");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x3a; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |ring, iovecs| {
                if iovecs[0].iov_base as usize == memory.address() {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                // SAFETY: the ring owns the bounce pool and unregisters it on exit.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        fail_first_wake(&mut ring);
        let (executor, shared) = ring_executor(&file, &pieces);
        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                done_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);

        let timeout = Duration::from_secs(10);
        assert_eq!(done.recv_timeout(timeout).unwrap(), Ok(()));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert_eq!(executor.close_failure(), Some(CloseError::BackendBreakdown));
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
        let mut actual = vec![0; payload.len()];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
    }

    #[test]
    fn wake_error_drain_retries_after_eintr() {
        let scratch = ScratchFile::new("wake-error-eintr");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        std::fs::write(&scratch.0, vec![0x3a; ALIGNMENT]).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.injected_completion = Some((WAKE_UP, -libc::EIO));
        // A fast read may finish before the interrupted wait. Keep its CQE
        // queued until the drain retries so the test always exercises EINTR.
        ring.completion_batch_size = 0;
        let mut waits = 0;
        ring.wait = Some(Box::new(move |ring, completion_batch_size| {
            waits += 1;
            match waits {
                1 => ring.submit(),
                2 => Err(io::Error::from_raw_os_error(libc::EINTR)),
                _ => {
                    *completion_batch_size = usize::MAX;
                    ring.submit_and_wait(1)
                }
            }
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                done_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        // The injected failure is the only wake completion. Clear the submit
        // signal so the retry waits for the read CQE.
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);

        wait_for_breakdown(&shared);
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert_eq!(done.try_recv(), Ok(Ok(())));
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn wake_error_retires_short_and_efault_completions_without_retrying() {
        let scratch = ScratchFile::new("wake-error-retryable-cqes");
        let file = DiskFile::create(&scratch.0, (2 * MAX_IO_BYTES) as u64).unwrap();
        std::fs::write(&scratch.0, vec![0x72; 2 * MAX_IO_BYTES]).unwrap();
        let memory = Memory::map(2 * MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        fail_first_wake(&mut ring);
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            if inflight.chunk.file_offset == 0 {
                (address, ALIGNMENT)
            } else {
                (0, remaining)
            }
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let (short_tx, short) = mpsc::channel();
        let (fault_tx, fault) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, MAX_IO_BYTES), move |report| {
                short_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        executor
            .submit(
                read_job(memory.address() + MAX_IO_BYTES, MAX_IO_BYTES, MAX_IO_BYTES),
                move |report| fault_tx.send(report.outcome).unwrap(),
            )
            .unwrap();
        spawn_ring(&executor, file, ring);

        let timeout = Duration::from_secs(10);
        assert_eq!(
            short.recv_timeout(timeout).unwrap(),
            Err(IoError::Short {
                expected: MAX_IO_BYTES,
                done: ALIGNMENT,
            })
        );
        assert_eq!(
            fault.recv_timeout(timeout).unwrap(),
            Err(IoError::Os(libc::EFAULT))
        );
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
    }

    #[test]
    fn a_pacer_panic_leaves_an_inflight_ring_read_to_retire() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("pacer-panic-with-inflight-read");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x5c; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let timeout = Duration::from_secs(10);
        let (submitted_tx, submitted) = mpsc::channel();
        let (reap_tx, reap) = mpsc::channel();
        let mut first_wait = true;
        ring.wait = Some(Box::new(move |ring, _| {
            if std::mem::take(&mut first_wait) {
                ring.submit()?;
                submitted_tx.send(()).unwrap();
                reap.recv_timeout(timeout).unwrap();
            }
            ring.submit_and_wait(1)
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        executor
            .spawn("test-uring-pacer".to_owned(), move |_| {
                submitted.recv_timeout(timeout).unwrap();
                panic!("pacer panic");
            })
            .unwrap();
        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                done_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);

        wait_for_breakdown(&shared);
        assert!(shared.queues.lock().has_inflight());
        reap_tx.send(()).unwrap();
        assert_eq!(done.recv_timeout(timeout).unwrap(), Err(IoError::Cancelled));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert_eq!(executor.close_failure(), Some(CloseError::WorkerPanic));
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
        let mut actual = vec![0; payload.len()];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
    }

    #[test]
    fn completion_callback_panic_keeps_the_ring_with_outstanding_data() {
        let scratch = ScratchFile::new("inflight-panic");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        // Leave the other slot occupied when the first data callback runs.
        ring.completion_batch_size = 1;
        let (executor, shared) = ring_executor(&file, &pieces);
        let (callback_tx, callback) = mpsc::channel();
        for offset in [0, ALIGNMENT] {
            let callback_tx = callback_tx.clone();
            executor
                .submit(
                    read_job(memory.address() + offset, offset, ALIGNMENT),
                    move |report| {
                        callback_tx.send(report.outcome).unwrap();
                        panic!("injected completion callback panic");
                    },
                )
                .unwrap();
        }
        let file_lifetime = spawn_ring(&executor, file, ring);
        assert_eq!(
            callback.recv_timeout(Duration::from_secs(10)).unwrap(),
            Ok(())
        );
        assert_eq!(
            executor.close(Duration::from_secs(10)),
            Err(CloseError::Unretired)
        );
        assert!(shared.unretired());
        assert!(ring_lifetime.upgrade().is_some());
        assert!(file_lifetime.upgrade().is_some());
        assert_eq!(executor.close(Duration::ZERO), Err(CloseError::Unretired));
        std::mem::forget(memory);
    }

    #[test]
    fn callback_panic_cancels_a_pending_retry_and_closes_admission() {
        let scratch = ScratchFile::new("panic-with-retry");
        let file = DiskFile::create(&scratch.0, (2 * MAX_IO_BYTES) as u64).unwrap();
        let memory = Memory::map(2 * MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.request_range = Some(Box::new(|_, address, _| (address, ALIGNMENT)));
        // Reap the wake poll and both data CQEs in one pass.
        ring.wait = Some(Box::new(|ring, _| ring.submit_and_wait(3)));
        let (executor, shared) = ring_executor(&file, &pieces);
        let first = read_job(memory.address(), 0, ALIGNMENT);
        executor
            .submit(first.clone(), |report| {
                assert_eq!(report.outcome, Ok(()));
                panic!("injected completion callback panic");
            })
            .unwrap();
        let (cancelled_tx, cancelled) = mpsc::channel();
        executor
            .submit(
                read_job(memory.address() + MAX_IO_BYTES, MAX_IO_BYTES, MAX_IO_BYTES),
                move |report| cancelled_tx.send(report.outcome).unwrap(),
            )
            .unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        assert_eq!(
            cancelled.recv_timeout(timeout).unwrap(),
            Err(IoError::Cancelled)
        );
        assert!(executor.broken());
        assert_eq!(executor.submit(first, |_| {}), Err(SubmitError::Closed));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn panic_while_staging_sqes_cancels_unsubmitted_jobs() {
        let scratch = ScratchFile::new("panic-before-submit");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, false);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            assert_eq!(inflight.chunk.file_offset, 0, "panic before submitting");
            (address, remaining)
        }));
        let (executor, _) = ring_executor(&file, &pieces);
        let (cancelled_tx, cancelled) = mpsc::channel();
        for offset in [0, ALIGNMENT] {
            let cancelled_tx = cancelled_tx.clone();
            executor
                .submit(
                    read_job(memory.address() + offset, offset, ALIGNMENT),
                    move |report| cancelled_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
        }
        spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        for _ in 0..2 {
            assert_eq!(
                cancelled.recv_timeout(timeout).unwrap(),
                Err(IoError::Cancelled)
            );
        }
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(ring_lifetime.upgrade().is_none());
    }

    #[test]
    fn short_io_retries_the_suffix_unless_cancelled_in_flight() {
        let scratch = ScratchFile::new("short-io");
        let file = DiskFile::create(&scratch.0, (2 * MAX_IO_BYTES) as u64).unwrap();
        let mut memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |_, _| {
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            })
            .unwrap();
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            (
                address,
                if inflight.done == 0 {
                    ALIGNMENT
                } else {
                    remaining
                },
            )
        }));
        let cancelled_offset = MAX_IO_BYTES as u64;
        ring.on_completion = Some(Box::new(move |shared, inflight, result| {
            if inflight.chunk.file_offset == cancelled_offset && inflight.done == 0 {
                assert_eq!(result, ALIGNMENT as i32);
                let finished = shared.queues.lock().cancel(inflight.chunk.job);
                assert!(finished.is_none(), "the issued chunk still holds the job");
            }
        }));
        let worker = Worker::start(ring);
        let mut payload = vec![0x25; ALIGNMENT];
        payload.extend(vec![0x53; ALIGNMENT]);
        memory.write_at(0, &payload);
        let mut io = Io {
            file_offset: 0,
            address: memory.address(),
            len: MAX_IO_BYTES,
        };
        assert_eq!(worker.run(&pieces, Direction::Write, io), Ok(()));
        memory.write_at(0, &vec![0; io.len]);
        assert_eq!(worker.run(&pieces, Direction::Read, io), Ok(()));
        let mut actual = vec![0; io.len];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);

        io.file_offset = cancelled_offset;
        assert_eq!(
            worker.run(&pieces, Direction::Write, io),
            Err(IoError::Cancelled)
        );
        let disk = std::fs::read(&scratch.0).unwrap();
        assert_eq!(&disk[..MAX_IO_BYTES], payload);
        assert_eq!(
            &disk[MAX_IO_BYTES..MAX_IO_BYTES + ALIGNMENT],
            &payload[..ALIGNMENT]
        );
        assert!(disk[MAX_IO_BYTES + ALIGNMENT..]
            .iter()
            .all(|&byte| byte == 0));
    }

    #[test]
    fn direct_unfixed_splits_io_reports_short_reads_and_retires_cancelled_jobs() {
        let scratch = ScratchFile::new("direct-unfixed");
        let file = DiskFile::create(&scratch.0, PIECE_LEN as u64).unwrap();
        let mut memory = Memory::map(PIECE_LEN).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let ring = Ring::with_buffer_registration(&file, &pieces, DEPTH, MAX_IO_BYTES, |_, _| {
            Err(io::Error::from_raw_os_error(libc::ENOMEM))
        })
        .unwrap();
        assert_eq!(ring.buffers.piece_routes, [PieceRoute::DirectUnfixed]);
        assert!(ring.buffers.bounce_pool.is_none());
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let payload = round_trip(&worker, &pieces, &mut memory, 0, 11);
        assert_eq!(std::fs::read(&scratch.0).unwrap(), payload);

        assert_eq!(
            unsafe { libc::ftruncate(file.raw_fd(), ALIGNMENT as libc::off_t) },
            0
        );
        let sentinel = 0xea;
        memory.write_at(0, &vec![sentinel; PIECE_LEN]);
        let io = Io {
            file_offset: 0,
            address: memory.address(),
            len: MAX_IO_BYTES,
        };
        assert_eq!(
            worker.run(&pieces, Direction::Read, io),
            Err(IoError::Short {
                expected: MAX_IO_BYTES,
                done: ALIGNMENT
            })
        );
        let mut actual = vec![0; PIECE_LEN];
        memory.read_at(0, &mut actual);
        assert_eq!(&actual[..ALIGNMENT], &payload[..ALIGNMENT]);
        // A short direct read may zero the rest of the requested range on ext4.
        assert!(actual[MAX_IO_BYTES..].iter().all(|&b| b == sentinel));
        assert_eq!(copies.load(Ordering::Relaxed), 0);

        let chunks = pieces.split(io, Direction::Write, MAX_IO_BYTES).unwrap();
        let (cancel_id, cancelled) = worker.admit(Direction::Write, chunks.clone(), false);
        let finished = worker.shared.queues.lock().cancel(cancel_id);
        dispatch::report(finished.into_iter().collect());
        let (_, closed) = worker.admit(Direction::Write, chunks, false);
        drop(worker);
        for receiver in [cancelled, closed] {
            let report = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(report.outcome, Err(IoError::Cancelled));
            assert_eq!(report.queued, None);
        }
        assert_eq!(std::fs::read(&scratch.0).unwrap(), payload[..ALIGNMENT]);
    }
}
