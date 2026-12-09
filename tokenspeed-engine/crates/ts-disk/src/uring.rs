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
    time::{Duration, Instant},
};

use io_uring::{opcode, squeue, types, IoUring};

use crate::{
    dispatch::{self, Chunk, Finished, Queues, Shared},
    executor::{Direction, IoError, Pieces, PIECE_BYTES},
    file::{short_io, DiskFile, ALIGNMENT},
    memory::{is_range_accessible, BounceMemory},
};

/// The user data of the eventfd poll; data requests use their slot index.
const WAKE_UP: u64 = u64::MAX;

/// Upper bound on transient retries per chunk so a broken device cannot
/// livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

/// Upper bound on `EINTR` retries around io_uring registration / teardown
/// syscalls so continuous signals cannot livelock startup or `Executor::close`.
const MAX_EINTR_RETRIES: usize = 64;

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
    route: PieceRoute,
    sq_sequence: u64,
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

enum RegistrationError {
    Register(io::Error),
    Unregister(io::Error),
}

impl RegistrationError {
    fn into_io(self) -> io::Error {
        match self {
            Self::Register(error) | Self::Unregister(error) => error,
        }
    }
}

struct Buffers {
    piece_routes: Vec<PieceRoute>,
    bounce_pool: Option<BounceMemory>,
    bounce_route: PieceRoute,
    registered_fixed: bool,
}

impl Buffers {
    #[cfg(test)]
    fn register(
        buffers: &[libc::iovec],
        depth: usize,
        max_io_bytes: usize,
        register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut bounce_pool = None;
        Self::register_with_pool(
            buffers,
            depth,
            max_io_bytes,
            &mut bounce_pool,
            register,
            unregister,
        )
    }

    fn register_with_pool(
        buffers: &[libc::iovec],
        depth: usize,
        max_io_bytes: usize,
        bounce_pool: &mut Option<BounceMemory>,
        mut register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut register = |iovecs: &[libc::iovec]| retry_eintr(|| register(iovecs));
        let unregister = || match retry_eintr(&mut unregister) {
            Ok(()) => Ok(()),
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => Ok(()),
            Err(error) => Err(error),
        };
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
                Self::register_per_piece(
                    buffers,
                    depth,
                    max_io_bytes,
                    error,
                    bounce_pool,
                    register,
                    unregister,
                )
            }
            Err(error) => Err(error),
        }
    }

    fn register_per_piece(
        buffers: &[libc::iovec],
        depth: usize,
        max_io_bytes: usize,
        error: io::Error,
        bounce_pool: &mut Option<BounceMemory>,
        mut register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut probes = buffers
            .iter()
            .map(|&buffer| {
                probe_piece(buffer, ALIGNMENT, &mut register, &mut unregister)
                    .map_err(RegistrationError::into_io)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut bounce_eligible: Option<bool> = None;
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
                *bounce_pool = Some(map_bounce_pool(depth, max_io_bytes)?);
            }
            // io_uring limits a fixed iovec to 1 GiB. Larger pools can still
            // serve ordinary reads and writes. When direct pieces are also
            // candidates, probe the bounce pool independently so an unsupported
            // file-backed MAP_SHARED mapping (such as on Linux 5.10) does not
            // crowd out valid direct fixed-buffer pieces.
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
            let bounce_buffer = match (bounce_buffer, bounce_eligible) {
                (_, Some(false)) => None,
                (Some(candidate), None) if !candidates.is_empty() => {
                    let probe = probe_piece(
                        candidate.buffer,
                        candidate.buffer.iov_len,
                        &mut register,
                        &mut unregister,
                    )
                    .map_err(RegistrationError::into_io)?;
                    let eligible =
                        matches!(probe, PieceProbe::ConfirmedDirect | PieceProbe::FirstPage);
                    bounce_eligible = Some(eligible);
                    eligible.then_some(candidate)
                }
                (other, _) => other,
            };
            let has_partial_probes = !full_probed && probes.contains(&PieceProbe::FirstPage);
            let same_as_bulk = candidates.len() == buffers.len() && bounce_buffer.is_none();
            if same_as_bulk
                && has_partial_probes
                && is_mapping_eligibility_errno(error.raw_os_error())
            {
                // Bulk registration failed with an error that can identify an
                // unsupported VMA beyond a piece's first page. Probe partially
                // checked pieces in full before size-ordered prefix search so
                // an ineligible smaller piece cannot exclude larger valid ones.
                for (&buffer, probe) in buffers.iter().zip(&mut probes) {
                    if *probe == PieceProbe::FirstPage {
                        *probe =
                            probe_piece(buffer, buffer.iov_len, &mut register, &mut unregister)
                                .map_err(RegistrationError::into_io)?;
                    }
                }
                full_probed = true;
                continue;
            }
            let skip_full_registration =
                same_as_bulk && is_unfixed_fallback_errno(error.raw_os_error());
            candidates.extend(bounce_buffer);
            match register_candidates(
                &mut candidates,
                skip_full_registration,
                has_partial_probes,
                &mut register,
                &mut unregister,
            ) {
                Ok(count) => {
                    candidates.truncate(count);
                    break candidates;
                }
                Err(RegistrationError::Unregister(error)) => return Err(error),
                Err(RegistrationError::Register(error))
                    if error.raw_os_error() == Some(libc::EFAULT)
                        && candidates.len() == 1
                        && candidates[0].piece_index.is_none() =>
                {
                    break Vec::new();
                }
                Err(RegistrationError::Register(error))
                    if has_partial_probes && is_mapping_eligibility_errno(error.raw_os_error()) =>
                {
                    // A first-page probe can miss a mapping boundary or
                    // unsupported VMA within a piece.
                    for (&buffer, probe) in buffers.iter().zip(&mut probes) {
                        if *probe == PieceProbe::FirstPage {
                            *probe =
                                probe_piece(buffer, buffer.iov_len, &mut register, &mut unregister)
                                    .map_err(RegistrationError::into_io)?;
                        }
                    }
                    full_probed = true;
                }
                Err(RegistrationError::Register(error)) => return Err(error),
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
            bounce_pool: bounce_pool.take(),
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

fn map_bounce_pool(depth: usize, max_io_bytes: usize) -> io::Result<BounceMemory> {
    let bytes = depth
        .checked_mul(max_io_bytes)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    BounceMemory::map(bytes)
}

fn retry_eintr<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 0..MAX_EINTR_RETRIES {
        match op() {
            Err(error) if error.raw_os_error() == Some(libc::EINTR) => continue,
            result => return result,
        }
    }
    op()
}

fn is_unfixed_fallback_errno(errno: Option<i32>) -> bool {
    matches!(
        errno,
        Some(libc::ENOMEM | libc::EINVAL | libc::E2BIG | libc::EPERM | libc::EOPNOTSUPP)
    )
}

fn is_mapping_eligibility_errno(errno: Option<i32>) -> bool {
    matches!(
        errno,
        Some(libc::EFAULT | libc::EOPNOTSUPP | libc::EINVAL | libc::EPERM)
    )
}

/// A first-page probe can detect an obvious EFAULT at low memlock cost.
/// A registration limit or permission error leaves the piece unprobed.
fn probe_piece(
    mut buffer: libc::iovec,
    probe_bytes: usize,
    register: &mut impl FnMut(&[libc::iovec]) -> io::Result<()>,
    unregister: &mut impl FnMut() -> io::Result<()>,
) -> Result<PieceProbe, RegistrationError> {
    let full_piece = buffer.iov_len <= probe_bytes;
    buffer.iov_len = buffer.iov_len.min(probe_bytes);
    match register(&[buffer]) {
        Ok(()) => {
            unregister().map_err(RegistrationError::Unregister)?;
            if full_piece {
                Ok(PieceProbe::ConfirmedDirect)
            } else {
                Ok(PieceProbe::FirstPage)
            }
        }
        Err(error) => match error.raw_os_error() {
            Some(libc::EFAULT) => Ok(PieceProbe::NeedsBounce),
            errno if is_unfixed_fallback_errno(errno) => Ok(PieceProbe::Unprobed),
            _ => Err(RegistrationError::Register(error)),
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
    probe_on_mapping_error: bool,
    register: &mut impl FnMut(&[libc::iovec]) -> io::Result<()>,
    unregister: &mut impl FnMut() -> io::Result<()>,
) -> Result<usize, RegistrationError> {
    if candidates.is_empty() {
        return Ok(0);
    }
    let treat_as_capacity_fallback = |errno: Option<i32>| {
        is_unfixed_fallback_errno(errno)
            && !(probe_on_mapping_error && is_mapping_eligibility_errno(errno))
    };
    let mut try_register = |selected: &[FixedCandidate]| {
        let mut canonical = selected.to_vec();
        canonical.sort_unstable_by_key(|candidate| candidate.piece_index.unwrap_or(usize::MAX));
        let buffers: Vec<_> = canonical.iter().map(|candidate| candidate.buffer).collect();
        register(&buffers)
    };
    if !skip_full_registration {
        match try_register(candidates) {
            Ok(()) => return Ok(candidates.len()),
            Err(error) if treat_as_capacity_fallback(error.raw_os_error()) => {}
            Err(error) => return Err(RegistrationError::Register(error)),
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
                unregister().map_err(RegistrationError::Unregister)?;
                lo = mid + 1;
            }
            Err(error) if treat_as_capacity_fallback(error.raw_os_error()) => hi = mid - 1,
            Err(error) => return Err(RegistrationError::Register(error)),
        }
    }
    // Memlock pressure may have changed since we released the best trial.
    while best > 0 {
        match try_register(&candidates[..best]) {
            Ok(()) => break,
            Err(error) if treat_as_capacity_fallback(error.raw_os_error()) => best -= 1,
            Err(error) => return Err(RegistrationError::Register(error)),
        }
    }
    Ok(best)
}

pub(crate) struct Ring {
    // Drop the ring before its registered bounce pool.
    ring: Option<IoUring>,
    fd: RawFd,
    depth: usize,
    max_io_bytes: usize,
    buffers: Buffers,
    r_disabled: bool,
    wake_poll_armed: bool,
    wake_poll_sq_sequence: Option<u64>,
    has_submitted: bool,
    sq_tail: u64,
    sq_head: u64,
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
    #[cfg(test)]
    short_io_probe: Option<Box<TestShortIoProbe>>,
}

#[cfg(test)]
type TestRequestRange = dyn FnMut(InFlight, usize, usize) -> (usize, usize) + Send;

#[cfg(test)]
type TestCompletion = dyn FnMut(&Shared, InFlight, i32) + Send;

#[cfg(test)]
type TestWait = dyn FnMut(&IoUring, &mut usize) -> io::Result<usize> + Send;

#[cfg(test)]
type TestUnregister = dyn FnMut(&IoUring) -> io::Result<()> + Send;

#[cfg(test)]
type TestShortIoProbe = dyn FnMut(Chunk, usize) -> Result<(), IoError> + Send;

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
    fn break_down(&mut self, shared: &Shared, sq_head: u64) -> Finished {
        let mut queues = shared.queues.lock();
        let mut finished = Vec::new();
        for (chunk, outcome) in self.outcomes.drain(..) {
            queues.finish(chunk, outcome, &mut finished);
        }
        finished.extend(queues.break_down());
        // These chunks count as in flight in the queues but have no SQE
        // referencing their memory.
        for inflight in self.retries.drain(..).chain(self.to_issue.drain(..)) {
            queues.finish(inflight.chunk, Err(IoError::Cancelled), &mut finished);
        }
        retire_slots(&mut self.slots, sq_head, &mut queues, &mut finished);
        drop(queues);
        shared.wake();
        finished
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

impl Drop for RingTeardown<'_> {
    fn drop(&mut self) {
        let Some(mut ring) = self.ring.take() else {
            return;
        };
        let has_unconsumed_sqes = ring.refresh_sq_head();
        if !self.completed {
            let finished = self.requests.break_down(self.shared, ring.sq_head);
            if let Some(extra) = dispatch::report_catching(finished) {
                tracing::error!(
                    panic = dispatch::panic_message(extra.as_ref()),
                    "disk cancellation callback panicked during ring teardown"
                );
                dispatch::discard_panic(extra);
            }
        }
        if self.requests.slots.iter().any(Option::is_some) {
            // Consumed data SQEs without a CQE may still reference the caller's
            // memory or the bounce pool. Keep the ring and its buffers alive.
            self.shared.mark_unretired();
            std::mem::forget(ring);
            return;
        }
        if ring.buffers.registered_fixed {
            if ring.wake_poll_armed
                && ring
                    .wake_poll_sq_sequence
                    .is_some_and(|seq| seq >= ring.sq_head)
            {
                // The kernel never consumed the PollAdd SQE, so no wake poll
                // request is active in the kernel and fixed buffers can be
                // unregistered directly without entering the ring.
                ring.wake_poll_armed = false;
                ring.wake_poll_sq_sequence = None;
            }
            if ring.wake_poll_armed {
                let eventfd = self
                    .shared
                    .eventfd
                    .as_ref()
                    .expect("the io_uring backend wakes through an eventfd")
                    .as_raw_fd();
                if let Err(error) =
                    ring.retire_wake_poll(self.shared, eventfd, !has_unconsumed_sqes)
                {
                    tracing::error!(%error, "retiring io_uring wake poll during teardown failed");
                }
                if ring.wake_poll_armed {
                    // PollAdd could not be proven retired; calling
                    // IORING_UNREGISTER_BUFFERS on Linux 5.10 risks an
                    // uninterruptible wait_for_completion hang.
                    self.shared.mark_unretired();
                    std::mem::forget(ring);
                    return;
                }
            }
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
            match self.unregister_buffers() {
                Ok(()) => {}
                Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {}
                Err(error) => {
                    if self.has_submitted {
                        // The kernel may still hold the registered bounce pool.
                        std::mem::forget(self.buffers.bounce_pool.take());
                    } else {
                        // Zero SQEs ever reached the kernel (e.g. startup
                        // rollback), so no I/O can touch these pages while
                        // deferred ring teardown releases any retained pins.
                        drop(self.ring.take());
                    }
                    tracing::error!(
                        %error,
                        "unregistering io_uring fixed buffers during Ring drop failed"
                    );
                }
            }
            self.buffers.registered_fixed = false;
        }
    }
}

fn build_ring(entries: u32) -> io::Result<(IoUring, bool)> {
    // Linux >= 6.1: bind single-issuer ownership when the worker activates
    // the ring, avoiding cross-thread kernel ring locks.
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
    // Linux 5.19..6.0: cooperative task_work without IPI interrupts.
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
        Self::with_buffer_ops(
            file,
            pieces,
            depth,
            max_io_bytes,
            |ring, iovecs| {
                // SAFETY: the caller keeps its pieces mapped until close succeeds.
                // The ring owns the bounce pool and drops it after tearing down
                // the ring. If data SQEs are still outstanding it keeps both.
                unsafe { ring.submitter().register_buffers(iovecs) }
            },
            |ring| ring.submitter().unregister_buffers(),
        )
    }

    #[cfg(test)]
    fn with_buffer_registration(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::with_buffer_ops(file, pieces, depth, max_io_bytes, register, |ring| {
            ring.submitter().unregister_buffers()
        })
    }

    fn with_buffer_ops(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        mut register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut(&IoUring) -> io::Result<()>,
    ) -> io::Result<Self> {
        struct StartupRing {
            ring: Option<IoUring>,
            bounce_pool: Option<BounceMemory>,
        }

        // One entry beyond the data requests for the armed wake-up poll.
        let entries = u32::try_from((depth + 1).next_power_of_two())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let (ring, r_disabled) = build_ring(entries)?;
        let mut startup = StartupRing {
            ring: Some(ring),
            bounce_pool: None,
        };
        let iovecs: Vec<libc::iovec> = pieces
            .iter()
            .map(|(start, end)| libc::iovec {
                iov_base: start as *mut libc::c_void,
                iov_len: end - start,
            })
            .collect();
        let ring_ref = startup.ring.as_ref().expect("startup ring initialized");
        let buffers = Buffers::register_with_pool(
            &iovecs,
            depth,
            max_io_bytes,
            &mut startup.bounce_pool,
            |iovecs| register(ring_ref, iovecs),
            || unregister(ring_ref),
        )?;
        Ok(Self {
            ring: startup.ring.take(),
            fd: file.raw_fd(),
            depth,
            max_io_bytes,
            buffers,
            r_disabled,
            wake_poll_armed: false,
            wake_poll_sq_sequence: None,
            has_submitted: false,
            sq_tail: 0,
            sq_head: 0,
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
            #[cfg(test)]
            short_io_probe: None,
        })
    }

    /// Refresh the kernel SQ head and report whether unconsumed SQEs remain.
    fn refresh_sq_head(&mut self) -> bool {
        let Some(ring) = &mut self.ring else {
            return false;
        };
        // Without SQPOLL, only io_uring_enter can advance the kernel SQ head.
        let submission = ring.submission();
        self.sq_head = self.sq_tail - submission.len() as u64;
        !submission.is_empty()
    }

    fn enable_ring(&mut self) -> io::Result<()> {
        let ring = self.ring.as_ref().expect("ring open");
        retry_eintr(|| ring.submitter().register_enable_rings())
    }

    fn unregister_buffers(&mut self) -> io::Result<()> {
        let Some(ring) = self.ring.as_ref() else {
            return Ok(());
        };
        #[cfg(test)]
        if let Some(mut unregister) = self.unregister.take() {
            return retry_eintr(|| unregister(ring));
        }
        retry_eintr(|| ring.submitter().unregister_buffers())
    }

    pub(crate) fn run(self, shared: &Shared) {
        let depth = self.depth;
        let callback_panic = {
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
            match ring.run_worker(shared, &mut teardown.requests) {
                Ok(None) => {
                    teardown.completed = true;
                    None
                }
                Ok(Some(payload)) => Some(payload),
                Err(error) => {
                    tracing::error!(%error, "io_uring broke down");
                    None
                }
            }
        };
        if let Some(payload) = callback_panic {
            std::panic::resume_unwind(payload);
        }
    }

    fn retire_wake_poll(
        &mut self,
        shared: &Shared,
        eventfd: RawFd,
        allow_submit: bool,
    ) -> io::Result<()> {
        let mut signalled = false;
        let mut retries = 0usize;
        while self.wake_poll_armed {
            if self.reap_completions_for_wake(eventfd)? {
                return Ok(());
            }
            if !signalled {
                // Signal the level-triggered eventfd so the armed PollAdd fires
                // and retires before IORING_UNREGISTER_BUFFERS (Linux 5.10).
                if let Err(error) = shared.try_wake() {
                    if self.reap_completions_for_wake(eventfd)? {
                        return Ok(());
                    }
                    return Err(error);
                }
                signalled = true;
            }
            let wait = if allow_submit {
                self.submit_and_wait()
            } else {
                self.wait_for_events_without_submit()
            };
            match wait {
                Ok(_) => {
                    if self.reap_completions_for_wake(eventfd)? {
                        return Ok(());
                    }
                    retries += 1;
                    if retries > MAX_EINTR_RETRIES {
                        return Err(io::Error::from_raw_os_error(libc::EIO));
                    }
                }
                Err(error) if matches!(error.raw_os_error(), Some(libc::EINTR | libc::EBUSY)) => {
                    retries += 1;
                    if retries > MAX_EINTR_RETRIES {
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    fn wait_for_events_without_submit(&self) -> io::Result<usize> {
        const IORING_ENTER_GETEVENTS: u32 = 1;
        let ring = self.ring.as_ref().expect("ring open");
        // SAFETY: to_submit == 0 instructs io_uring_enter not to consume any
        // unconsumed SQEs from the SQ ring, only to wait for the already-armed
        // PollAdd CQE on the signalled eventfd.
        unsafe {
            ring.submitter()
                .enter::<libc::sigset_t>(0, 1, IORING_ENTER_GETEVENTS, None)
        }
    }

    fn reap_completions_for_wake(&mut self, eventfd: RawFd) -> io::Result<bool> {
        for (user_data, result) in self.reap_completions() {
            if user_data == WAKE_UP {
                self.wake_poll_armed = false;
                self.wake_poll_sq_sequence = None;
                if result < 0 {
                    return Err(io::Error::from_raw_os_error(-result));
                }
                drain_eventfd(eventfd)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn run_worker(
        &mut self,
        shared: &Shared,
        requests: &mut Requests,
    ) -> io::Result<Option<Box<dyn std::any::Any + Send>>> {
        if self.r_disabled {
            self.enable_ring()?;
            self.r_disabled = false;
        }
        let eventfd = shared
            .eventfd
            .as_ref()
            .expect("the io_uring backend wakes through an eventfd")
            .as_raw_fd();
        let mut submit_retry = SubmitRetry::default();
        loop {
            let Requests {
                free,
                slots,
                retries,
                to_issue,
                outcomes,
            } = &mut *requests;
            let sq_space = {
                let submission = self.ring.as_mut().expect("ring open").submission();
                let avail = submission.capacity().saturating_sub(submission.len());
                if self.wake_poll_armed {
                    avail
                } else {
                    avail.saturating_sub(1)
                }
            };
            let max_issue = free.len().min(sq_space);
            let mut cancelled = Vec::new();
            let (closing, stop) = {
                let mut queues = shared.queues.lock();
                while to_issue.len() < max_issue {
                    let inflight = match retries.pop_front() {
                        Some(mut inflight) => {
                            if !queues.can_retry(inflight.chunk) {
                                queues.finish(
                                    inflight.chunk,
                                    Err(IoError::Cancelled),
                                    &mut cancelled,
                                );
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
                                sq_sequence: 0,
                            },
                            None => break,
                        },
                    };
                    to_issue.push(inflight);
                }
                let closing = queues.closing();
                let stop = closing
                    && queues.drained()
                    && retries.is_empty()
                    && to_issue.is_empty()
                    && free.len() == self.depth;
                (closing, stop)
            };
            if !cancelled.is_empty() {
                shared.work.notify_all();
            }
            if let Some(payload) = dispatch::report_catching(cancelled) {
                return Ok(Some(payload));
            }
            if stop {
                if self.wake_poll_armed {
                    self.retire_wake_poll(shared, eventfd, true)?;
                }
                return Ok(None);
            }
            // Stage bounced writes via fault-safe memfd copy before touching the
            // SQ or consuming slots, keeping unsubmitted chunks in `to_issue` so
            // RingTeardown cancels them cleanly on any unwind.
            let mut staged_addresses = Vec::with_capacity(to_issue.len());
            let mut idx = 0usize;
            while idx < to_issue.len() {
                let inflight = to_issue[idx];
                let chunk = inflight.chunk;
                let caller_address = chunk.address + inflight.done;
                let remaining = chunk.len - inflight.done;
                let slot = free[free.len() - 1 - staged_addresses.len()];
                let address = if inflight.route.bounced() {
                    let pool = self
                        .buffers
                        .bounce_pool
                        .as_ref()
                        .expect("bounce routes have a pool");
                    assert!(remaining <= self.max_io_bytes);
                    if chunk.direction == Direction::Write {
                        if let Err(errno) = pool.copy_from_caller(
                            slot * self.max_io_bytes,
                            caller_address,
                            remaining,
                        ) {
                            to_issue.remove(idx);
                            outcomes.push((chunk, Err(IoError::Os(errno))));
                            continue;
                        }
                        #[cfg(test)]
                        self.bounce_copies
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    pool.address() + slot * self.max_io_bytes
                } else {
                    caller_address
                };
                #[cfg(test)]
                let (address, remaining) = match &mut self.request_range {
                    Some(range) => range(inflight, address, remaining),
                    None => (address, remaining),
                };
                staged_addresses.push((address, remaining));
                idx += 1;
            }
            if !outcomes.is_empty() {
                let mut finished = Vec::new();
                {
                    let mut queues = shared.queues.lock();
                    for (chunk, outcome) in outcomes.drain(..) {
                        queues.finish(chunk, outcome, &mut finished);
                    }
                }
                shared.work.notify_all();
                if let Some(payload) = dispatch::report_catching(finished) {
                    return Ok(Some(payload));
                }
                if to_issue.is_empty() {
                    continue;
                }
            }
            {
                let mut submission = self.ring.as_mut().expect("ring open").submission();
                if !self.wake_poll_armed && !closing && !submission.is_full() {
                    // POLLIN is level-triggered. Never arm a new wake poll once
                    // closing is observed: Linux 5.10 buffer unregistration
                    // waits for pending ring requests including PollAdd.
                    let poll = opcode::PollAdd::new(types::Fd(eventfd), libc::POLLIN as _)
                        .build()
                        .user_data(WAKE_UP);
                    let seq = self.sq_tail;
                    // SAFETY: Shared owns the fd and the poll has no write buffer.
                    unsafe { submission.push(&poll) }.expect("the ring has room for the wake-up");
                    self.wake_poll_armed = true;
                    self.wake_poll_sq_sequence = Some(seq);
                    self.has_submitted = true;
                    self.sq_tail += 1;
                }
                for (address, remaining) in staged_addresses {
                    let mut inflight = to_issue.remove(0);
                    let slot = free.pop().expect("free slot reserved for to_issue");
                    inflight.sq_sequence = self.sq_tail;
                    slots[slot] = Some(inflight);
                    let req = request(self.fd, inflight, address, remaining).user_data(slot as u64);
                    // SAFETY: the chunk (or bounce slot) stays mapped; its slot
                    // is already recorded as in flight before entering the SQ.
                    unsafe { submission.push(&req) }.expect("the ring has an entry for every slot");
                    self.sq_tail += 1;
                    self.has_submitted = true;
                }
            }
            if !self.wake_poll_armed && free.len() == self.depth {
                continue;
            }
            let sq_head_before = self.sq_head;
            self.has_submitted = true;
            let enter = self.submit_and_wait();
            let has_pending_sqes = self.refresh_sq_head();
            #[cfg(test)]
            let mut completions = self.reap_completions();
            #[cfg(not(test))]
            let completions = self.reap_completions();
            #[cfg(test)]
            completions.extend(self.injected_completion.take());
            let progressed = self.sq_head != sq_head_before || !completions.is_empty();
            let delay = submit_retry.delay(enter, progressed, has_pending_sqes, Instant::now());
            let mut wake_error = None;
            for (user_data, result) in completions {
                if user_data == WAKE_UP {
                    self.wake_poll_armed = false;
                    self.wake_poll_sq_sequence = None;
                    if result < 0 {
                        wake_error.get_or_insert_with(|| io::Error::from_raw_os_error(-result));
                        continue;
                    }
                    // Drain before checking the queues again. Producers update
                    // the queues before they signal the fd.
                    if let Err(error) = drain_eventfd(eventfd) {
                        wake_error.get_or_insert(error);
                    }
                    continue;
                }
                let slot = usize::try_from(user_data).expect("a slot index");
                let mut inflight = slots[slot]
                    .take()
                    .expect("a completion of an issued request");
                #[cfg(test)]
                if let Some(on_completion) = &mut self.on_completion {
                    on_completion(shared, inflight, result);
                }
                let outcome = match self.data_outcome(slot, inflight, result) {
                    Err(IoError::Os(libc::EINTR | libc::EAGAIN | libc::EBUSY))
                        if inflight.retries < MAX_TRANSIENT_RETRIES =>
                    {
                        inflight.retries += 1;
                        None
                    }
                    Err(IoError::Os(libc::EFAULT))
                        if inflight.route == PieceRoute::DirectUnfixed
                            && is_range_accessible(
                                inflight.chunk.address,
                                inflight.chunk.len,
                                inflight.chunk.direction == Direction::Read,
                            ) =>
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
                    Err(IoError::Short {
                        done, eof: false, ..
                    }) if done > inflight.done && (done - inflight.done) % ALIGNMENT == 0 => {
                        // O_DIRECT can resume after aligned progress when not at EOF.
                        inflight.done = done;
                        inflight.retries = 0;
                        None
                    }
                    outcome => Some(outcome),
                };
                free.push(slot);
                if let Some(outcome) = outcome {
                    outcomes.push((inflight.chunk, outcome));
                } else {
                    retries.push_back(inflight);
                }
            }
            if let Some(error) = wake_error {
                return Err(error);
            }
            let delay = delay?;
            let mut finished = Vec::new();
            if !outcomes.is_empty() {
                let mut queues = shared.queues.lock();
                for (chunk, outcome) in outcomes.drain(..) {
                    queues.finish(chunk, outcome, &mut finished);
                }
            }
            shared.work.notify_all();
            if let Some(payload) = dispatch::report_catching(finished) {
                return Ok(Some(payload));
            }
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }

    fn probe_short_io(&mut self, chunk: Chunk, done: usize) -> Result<(), IoError> {
        #[cfg(test)]
        if let Some(probe) = &mut self.short_io_probe {
            return probe(chunk, done);
        }
        short_io(self.fd, chunk, done)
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
        let copy_result =
            if n != 0 && inflight.route.bounced() && inflight.chunk.direction == Direction::Read {
                let pool = self
                    .buffers
                    .bounce_pool
                    .as_ref()
                    .expect("bounce routes have a pool");
                let res = pool
                    .copy_to_caller(
                        slot * self.max_io_bytes,
                        inflight.chunk.address + inflight.done,
                        n,
                    )
                    .map_err(IoError::Os);
                #[cfg(test)]
                if res.is_ok() {
                    self.bounce_copies
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                res
            } else {
                Ok(())
            };
        if n != remaining {
            let short = self.probe_short_io(inflight.chunk, inflight.done + n);
            // Preserve confirmed backing-file EOF or fstat OS faults over a
            // destination EFAULT while still delivering any valid prefix bytes.
            if matches!(
                short,
                Err(IoError::Short { eof: true, .. } | IoError::Os(_))
            ) {
                return short;
            }
            copy_result?;
            return short;
        }
        copy_result
    }

    fn reap_completions(&mut self) -> Vec<(u64, i32)> {
        let completions = self.ring.as_mut().expect("ring open").completion();
        #[cfg(test)]
        let completions = completions.take(self.completion_batch_size);
        completions
            .map(|completion| (completion.user_data(), completion.result()))
            .collect()
    }

    fn submit_and_wait(&mut self) -> io::Result<usize> {
        let ring = self.ring.as_ref().expect("ring open");
        #[cfg(test)]
        if let Some(wait) = &mut self.wait {
            return wait(ring, &mut self.completion_batch_size);
        }
        ring.submit_and_wait(1)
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

// memlock is shared across the real registration tests.
#[cfg(test)]
pub(crate) static FIXED_BUFFER_TESTS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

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
        memory::Memory,
    };

    const DEPTH: usize = 2;
    const MAX_IO_BYTES: usize = 2 * ALIGNMENT;
    const PIECE_LEN: usize = 5 * ALIGNMENT;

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

    fn kernel_supports_fixed_bounce(depth: usize, max_io_bytes: usize) -> bool {
        let Ok(ring) = IoUring::new(2) else {
            return false;
        };
        let Ok(pool) = map_bounce_pool(depth, max_io_bytes) else {
            return false;
        };
        let iovec = libc::iovec {
            iov_base: pool.address() as *mut libc::c_void,
            iov_len: pool.size(),
        };
        // SAFETY: `pool` stays mapped until unregistered or `ring` drops.
        let ok = unsafe { ring.submitter().register_buffers(&[iovec]) }.is_ok();
        if ok {
            let _ = retry_eintr(|| ring.submitter().unregister_buffers());
        }
        ok
    }

    fn has_cap_ipc_lock() -> bool {
        const CAP_IPC_LOCK_BIT: u32 = 14;
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
            return false;
        };
        for line in status.lines() {
            if let Some(hex) = line.strip_prefix("CapEff:") {
                if let Ok(mask) = u64::from_str_radix(hex.trim(), 16) {
                    return (mask & (1u64 << CAP_IPC_LOCK_BIT)) != 0;
                }
            }
        }
        false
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
            let chunks = pieces.split(io, 0, direction, MAX_IO_BYTES).unwrap();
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
        assert_eq!(ring.buffers.piece_routes[1], PieceRoute::Fixed(0));
        assert!(
            matches!(
                ring.buffers.piece_routes[0],
                PieceRoute::BounceFixed(1) | PieceRoute::BounceUnfixed
            ),
            "unexpected bounce route for EFAULT piece: {:?}",
            ring.buffers.piece_routes[0]
        );
    }

    #[test]
    fn unsupported_bounce_mapping_keeps_direct_pieces_fixed() {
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
                if iovecs
                    .iter()
                    .any(|iov| !input.iter().any(|piece| piece.iov_base == iov.iov_base))
                {
                    return Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::Fixed(0), PieceRoute::BounceUnfixed]
        );
        assert!(buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_some());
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
        // An unexpected error from probing the bounce pool.
        check(
            &[
                Some(libc::EFAULT),
                None,
                Some(libc::EFAULT),
                Some(libc::EBADF),
            ],
            None,
            libc::EBADF,
        );
        // An unexpected error from the full-piece probe after combined EFAULT.
        check(
            &[
                Some(libc::EFAULT),
                None,
                Some(libc::EFAULT),
                None,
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
                None,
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
        let bounce_fixed_supported =
            bounced.fixed_index().is_some() && kernel_supports_fixed_bounce(DEPTH, MAX_IO_BYTES);
        let expected_bounced = if bounced.fixed_index().is_some() && !bounce_fixed_supported {
            PieceRoute::BounceUnfixed
        } else {
            bounced
        };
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
                    || (matches!(direct, PieceRoute::DirectUnfixed)
                        && iovecs.iter().any(|iov| {
                            iov.iov_base as usize == staging.address() && iov.iov_len > ALIGNMENT
                        }))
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
                expected_bounced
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
                done: ALIGNMENT,
                eof: true,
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
        // Mutating RLIMIT_MEMLOCK affects the entire process; run in an
        // isolated subprocess so concurrent tests (including executor startup
        // tests) never observe the lowered soft limit. Hold FIXED_BUFFER_TESTS
        // in the parent across the subprocess run because Linux accounts
        // RLIMIT_MEMLOCK per UID across concurrent io_uring registrations.
        const SUBPROCESS_ENV: &str = "TS_DISK_RUN_MEMLOCK_SUBPROCESS";
        if std::env::var_os(SUBPROCESS_ENV).is_none() {
            let _fixed = FIXED_BUFFER_TESTS.lock();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "uring::tests::real_memlock_subset_uses_fixed_and_unfixed_io_in_either_order",
                    "--nocapture",
                ])
                .env(SUBPROCESS_ENV, "1")
                .output()
                .expect("spawn isolated memlock test subprocess");
            assert!(
                output.status.success(),
                "isolated memlock test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        if has_cap_ipc_lock() {
            // CAP_IPC_LOCK bypasses RLIMIT_MEMLOCK enforcement in Linux.
            return;
        }
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        if !has_memlock(&[page_size]) {
            return;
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

        // Find the smallest page-aligned RLIMIT_MEMLOCK budget that fits ring
        // creation (which Linux < 5.12 charges against RLIMIT_MEMLOCK) plus a
        // 1-page fixed buffer, while rejecting a 2-page fixed buffer with ENOMEM.
        let entries = u32::try_from((DEPTH + 1).next_power_of_two()).unwrap();
        let probe_mem = Memory::map(2 * page_size).unwrap();
        let one_page_iov = [libc::iovec {
            iov_base: probe_mem.address() as *mut libc::c_void,
            iov_len: page_size,
        }];
        let two_page_iov = [libc::iovec {
            iov_base: probe_mem.address() as *mut libc::c_void,
            iov_len: 2 * page_size,
        }];
        let max_probe_pages = if original.rlim_cur == libc::RLIM_INFINITY {
            64usize
        } else {
            usize::try_from(original.rlim_cur / page_size as libc::rlim_t)
                .unwrap_or(64)
                .min(64)
        };
        let mut chosen_budget = None;
        for pages in 1..=max_probe_pages {
            let budget = (pages * page_size) as libc::rlim_t;
            let limit = libc::rlimit {
                rlim_cur: budget,
                rlim_max: original.rlim_max,
            };
            // SAFETY: isolated subprocess; safe to adjust the soft limit here.
            assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) }, 0);
            let Ok((probe_ring, _)) = build_ring(entries) else {
                continue;
            };
            // SAFETY: `probe_mem` stays mapped across register/unregister.
            let one_ok = unsafe { probe_ring.submitter().register_buffers(&one_page_iov) }.is_ok();
            if one_ok {
                let _ = probe_ring.submitter().unregister_buffers();
                // SAFETY: `probe_mem` stays mapped across register/unregister.
                let two_res = unsafe { probe_ring.submitter().register_buffers(&two_page_iov) };
                if two_res.as_ref().err().and_then(io::Error::raw_os_error) == Some(libc::ENOMEM) {
                    chosen_budget = Some(budget);
                    break;
                }
                if two_res.is_ok() {
                    let _ = probe_ring.submitter().unregister_buffers();
                }
            }
        }
        let Some(budget) = chosen_budget else {
            // Environment does not enforce a 1-vs-2 page RLIMIT_MEMLOCK split
            // (e.g. insufficient inherited limit or non-RLIMIT accounting).
            return;
        };
        let limit = libc::rlimit {
            rlim_cur: budget,
            rlim_max: original.rlim_max,
        };
        // SAFETY: isolated subprocess; keep the exact calibrated soft limit.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) }, 0);
        drop(probe_mem);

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
        const HOLE: usize = 32 * 1024 * 1024;
        struct PartialMapping {
            base: *mut libc::c_void,
            len: usize,
        }
        impl Drop for PartialMapping {
            fn drop(&mut self) {
                // SAFETY: unmaps only the remaining owned prefix.
                unsafe { libc::munmap(self.base, self.len) };
            }
        }
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let prefix = page_size.max(ALIGNMENT);
        let total = prefix + HOLE;
        // SAFETY: fresh anonymous mapping sized for OS page alignment plus a 32 MiB hole.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        let mut mapping = PartialMapping { base, len: total };
        // SAFETY: `base..base+prefix` is mapped and writable.
        unsafe { std::ptr::write_bytes(base.cast::<u8>(), 0x5a, ALIGNMENT) };

        let scratch = ScratchFile::new("unmapped-after-direct");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let pieces = Pieces::new(&[(base as usize, prefix + page_size)]).unwrap();
        let ring = unfixed_ring(&file, &pieces, false);
        let copies = ring.bounce_copies.clone();
        let worker = Worker::start(ring);
        let first_io = Io {
            file_offset: 0,
            address: base as usize,
            len: ALIGNMENT,
        };
        assert_eq!(worker.run(&pieces, Direction::Write, first_io), Ok(()));
        assert_eq!(copies.load(Ordering::Relaxed), 0);

        // Unmap the 32 MiB suffix so parallel tests are unlikely to reclaim the VA.
        let second_addr = base as usize + prefix;
        // SAFETY: `second_addr..second_addr+HOLE` is the upper region owned by `mapping`.
        assert_eq!(
            unsafe { libc::munmap(second_addr as *mut libc::c_void, HOLE) },
            0
        );
        mapping.len = prefix;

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
    fn teardown_unregister_retries_eintr_accepts_enxio_and_bounds_eintr_retries() {
        for (first_err, expected_calls) in [(libc::EINTR, 2usize), (libc::ENXIO, 1usize)] {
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
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let calls_cb = calls.clone();
            ring.unregister = Some(Box::new(move |_| {
                if calls_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(io::Error::from_raw_os_error(first_err))
                } else {
                    Ok(())
                }
            }));
            let (executor, shared) = ring_executor(&file, &pieces);
            let file_lifetime = spawn_ring(&executor, file, ring);

            assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
            assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
            assert!(!shared.unretired());
            assert!(ring_lifetime.upgrade().is_none());
            assert!(file_lifetime.upgrade().is_none());
        }

        // Continuous EINTR must hit MAX_EINTR_RETRIES and degrade to Unretired
        // instead of livelocking teardown.
        let scratch = ScratchFile::new("teardown-unregister-eintr-cap");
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
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_cb = calls.clone();
        ring.unregister = Some(Box::new(move |_| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            Err(io::Error::from_raw_os_error(libc::EINTR))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        spawn_ring(&executor, file, ring);
        assert_eq!(
            executor.close(Duration::from_secs(10)),
            Err(CloseError::Unretired)
        );
        assert_eq!(calls.load(Ordering::SeqCst), MAX_EINTR_RETRIES + 1);
        assert!(shared.unretired());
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
        let bounce_fixed_supported = fixed && kernel_supports_fixed_bounce(1, ALIGNMENT);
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
        let registered = ring.buffers.registered_fixed;
        assert_eq!(registered, bounce_fixed_supported);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let (unregistered_tx, unregistered) = mpsc::channel();
        ring.unregister = Some(Box::new(move |ring| {
            let result = ring.submitter().unregister_buffers();
            unregistered_tx.send(result.is_ok()).unwrap();
            result
        }));
        let mut waits = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            waits += 1;
            if waits == 2 {
                // Leave a real wake poll armed as breakdown begins; subsequent
                // calls delegate so retire_wake_poll can reap WAKE_UP on both
                // Linux 5.10 and Linux 6.1+ (DEFER_TASKRUN).
                ring.submit()?;
                return Err(io::Error::from_raw_os_error(libc::EIO));
            }
            ring.submit_and_wait(1)
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        shared.wake();
        spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        if registered {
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
                done: ALIGNMENT,
                eof: true,
            })
        );
        let mut actual = vec![0; PIECE_LEN];
        memory.read_at(0, &mut actual);
        assert_eq!(&actual[..ALIGNMENT], &payload[..ALIGNMENT]);
        // A short direct read may zero the rest of the requested range on ext4.
        assert!(actual[MAX_IO_BYTES..].iter().all(|&b| b == sentinel));
        assert_eq!(copies.load(Ordering::Relaxed), 0);

        let chunks = pieces.split(io, 0, Direction::Write, MAX_IO_BYTES).unwrap();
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

    #[test]
    fn demote_to_bounce_reuses_existing_bounce_fixed_pool() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        // Piece 0 fails registration with EFAULT -> registers bounce pool as
        // BounceFixed(0). Piece 1 falls back to DirectUnfixed on ENOMEM.
        let mut buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs.iter().any(|iov| iov.iov_base == input[0].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                if iovecs.iter().any(|iov| iov.iov_base == input[1].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::BounceFixed(0), PieceRoute::DirectUnfixed]
        );
        let bounce_addr = buffers.bounce_pool.as_ref().unwrap().address();
        buffers.demote_to_bounce(1, DEPTH, MAX_IO_BYTES).unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::BounceFixed(0), PieceRoute::BounceFixed(0)]
        );
        assert_eq!(buffers.bounce_pool.as_ref().unwrap().address(), bounce_addr);
    }

    #[test]
    fn normal_close_retires_armed_wake_poll_before_unregister() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("close-retires-wake-poll");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x6du8; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let fixed = has_memlock(&[ALIGNMENT]);
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |ring, iovecs| {
                if !fixed {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                // SAFETY: caller mapping stays valid until close completes.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        let (executor, shared) = ring_executor(&file, &pieces);
        let (started_tx, started) = mpsc::channel();
        let (release_tx, release) = mpsc::channel();
        let mut wait_calls = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            wait_calls += 1;
            if wait_calls == 1 {
                // First submit submits both the armed wake PollAdd and the read SQE.
                // Hold the worker until close() has closed the queues and woken eventfd,
                // then reap ONLY the wake CQE first so the next loop runs while closing
                // with the read still in flight, ensuring no second PollAdd is armed.
                let n = ring.submit_and_wait(1)?;
                started_tx.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(10)).unwrap();
                return Ok(n);
            }
            ring.submit_and_wait(1)
        }));
        // Force reaping one CQE at a time so WAKE_UP and data CQE are processed
        // on separate turns (reproducing the Linux 5.10 PollAdd re-arm hazard).
        ring.completion_batch_size = 1;
        let (done_tx, done) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                done_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        started.recv_timeout(Duration::from_secs(10)).unwrap();
        let closer_shared = shared.clone();
        let close_thread = thread::spawn(move || executor.close(Duration::from_secs(10)));
        // Wait until close() has set queues.closing() and written to eventfd.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !closer_shared.queues.lock().closing() {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        release_tx.send(()).unwrap();
        assert_eq!(
            done.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(IoError::Cancelled)
        );
        assert_eq!(close_thread.join().unwrap(), Ok(()));
        assert!(!shared.unretired());
        assert!(file_lifetime.upgrade().is_none());
        let mut actual = vec![0u8; ALIGNMENT];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);

        // Also exercise the race where `queues.close()` is observed before
        // `eventfd` is signalled, leaving `wake_poll_armed == true` with
        // eventfd == 0 at `stop`: `retire_wake_poll` must signal and reap
        // WAKE_UP itself before `unregister_buffers()`.
        let scratch2 = ScratchFile::new("close-retires-unsignalled-wake-poll");
        let file2 = DiskFile::create(&scratch2.0, ALIGNMENT as u64).unwrap();
        std::fs::write(&scratch2.0, &payload).unwrap();
        let memory2 = Memory::map(ALIGNMENT).unwrap();
        let pieces2 = Pieces::new(&[(memory2.address(), memory2.size())]).unwrap();
        let mut ring2 =
            Ring::with_buffer_registration(&file2, &pieces2, 1, ALIGNMENT, |ring, iovecs| {
                if !fixed {
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                // SAFETY: caller mapping stays valid until close completes.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        let (executor2, shared2) = ring_executor(&file2, &pieces2);
        let close_shared2 = shared2.clone();
        ring2.on_completion = Some(Box::new(move |_, _, _| {
            // Mark queues closing without signalling eventfd, so the next loop
            // reaches `stop == true` with `wake_poll_armed == true` and eventfd == 0.
            let _ = close_shared2.queues.lock().close();
        }));
        let wait_calls2 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wait_calls2_hook = wait_calls2.clone();
        ring2.wait = Some(Box::new(move |ring, _| {
            wait_calls2_hook.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            ring.submit_and_wait(1)
        }));
        let (done2_tx, done2) = mpsc::channel();
        executor2
            .submit(read_job(memory2.address(), 0, ALIGNMENT), move |report| {
                done2_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        // Drain the submit wake before starting the worker so PollAdd stays
        // armed and unsignalled when on_completion closes queues.
        drain_eventfd(shared2.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file2_lifetime = spawn_ring(&executor2, file2, ring2);
        assert_eq!(
            done2.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(IoError::Cancelled)
        );
        assert_eq!(executor2.close(Duration::from_secs(10)), Ok(()));
        assert!(
            wait_calls2.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "retire_wake_poll must wait for WAKE_UP on the armed unsignalled poll"
        );
        assert!(!shared2.unretired());
        assert!(file2_lifetime.upgrade().is_none());
    }

    #[test]
    fn retire_wake_poll_failure_skips_unregister_and_marks_unretired() {
        let scratch = ScratchFile::new("retire-wake-poll-failure");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |_, _| Ok(())).unwrap();
        // Use DirectUnfixed for the read SQE so the mock-registered ring works
        // even under `ulimit -l 0`, while keeping `registered_fixed = true`.
        ring.buffers.piece_routes[0] = PieceRoute::DirectUnfixed;
        assert!(ring.buffers.registered_fixed);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let unregister_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let unregister_flag = unregister_called.clone();
        ring.unregister = Some(Box::new(move |_| {
            unregister_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }));
        // Submit PollAdd to the kernel on the first wait while withholding CQE
        // visibility so PollAdd remains unretired across breakdown's wake, and
        // fail every subsequent enter with EIO so retire_wake_poll fails with
        // wake_poll_armed == true on both Linux 5.10 and Linux 6.1+.
        ring.completion_batch_size = 0;
        let mut waits = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            waits += 1;
            if waits == 1 {
                let _ = ring.submit();
            }
            Err(io::Error::from_raw_os_error(libc::EIO))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        assert_eq!(
            executor.close(Duration::from_secs(10)),
            Err(CloseError::Unretired)
        );
        assert!(
            !unregister_called.load(std::sync::atomic::Ordering::SeqCst),
            "unregister_buffers must not run while PollAdd remains armed"
        );
        assert!(shared.unretired());
        assert!(ring_lifetime.upgrade().is_some());
        assert!(file_lifetime.upgrade().is_some());
        std::mem::forget(memory);
    }

    #[test]
    fn callback_panic_with_armed_wake_poll_retires_poll_before_unregister() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("callback-panic-retires-wake-poll");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let fixed = has_memlock(&[memory.size()]);
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |ring, iovecs| {
                if !fixed {
                    return Ok(());
                }
                // SAFETY: caller mapping stays valid until close completes.
                unsafe { ring.submitter().register_buffers(iovecs) }
            })
            .unwrap();
        if !fixed {
            ring.buffers.piece_routes[0] = PieceRoute::DirectUnfixed;
        }
        assert!(ring.buffers.registered_fixed);
        let unregistered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let unregistered_flag = unregistered.clone();
        ring.unregister = Some(Box::new(move |ring| {
            unregistered_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            if fixed {
                ring.submitter().unregister_buffers()
            } else {
                Ok(())
            }
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let (ran_tx, ran) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |_| {
                ran_tx.send(()).unwrap();
                panic!("callback panic with armed wake poll");
            })
            .unwrap();
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        ran.recv_timeout(Duration::from_secs(10)).unwrap();
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(unregistered.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!shared.unretired());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn real_mixed_rw_ro_vma_transfers_via_bounce_and_rejects_ro_read_with_efault() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        // SAFETY: sysconf takes a constant and does not dereference a pointer.
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let first_payload = vec![0x31u8; page_size];
        let second_payload = vec![0x7eu8; page_size];

        let make_mixed_memory = || {
            let mut memory = Memory::map(2 * page_size).unwrap();
            memory.write_at(0, &first_payload);
            memory.write_at(page_size, &second_payload);
            // SAFETY: second page is owned by `memory`.
            assert_eq!(
                unsafe {
                    libc::mprotect(
                        (memory.address() + page_size) as *mut libc::c_void,
                        page_size,
                        libc::PROT_READ,
                    )
                },
                0
            );
            memory
        };

        let verify_transfers = |file: DiskFile,
                                scratch_path: &std::path::Path,
                                mut memory: Memory,
                                pieces: Pieces,
                                ring: Ring,
                                expect_bounced: bool| {
            let bounce_copies = ring.bounce_copies.clone();
            if expect_bounced {
                assert!(
                    ring.buffers.piece_routes[0].bounced(),
                    "mixed RW/RO piece must route via bounce, got {:?}",
                    ring.buffers.piece_routes[0]
                );
            }
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: 2,
                    write_depth: 1,
                },
                Some(new_eventfd().unwrap()),
            ));
            let executor = Executor::new(shared.clone(), pieces, file.size(), 2 * page_size);
            executor
                .spawn("ts-disk-pacer-test".to_owned(), move |shared| {
                    dispatch::pace(shared, 1 << 30, 2 * page_size);
                })
                .unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);
            let run_job = |job: Job| {
                let (tx, rx) = mpsc::channel();
                executor
                    .submit(job, move |report| tx.send(report.outcome).unwrap())
                    .unwrap();
                rx.recv_timeout(Duration::from_secs(10)).unwrap()
            };

            // 1. Write spanning both the RW prefix and RO suffix succeeds.
            assert_eq!(
                run_job(Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: memory.address(),
                        len: 2 * page_size,
                    }],
                }),
                Ok(())
            );
            let disk = std::fs::read(scratch_path).unwrap();
            assert_eq!(&disk[..page_size], &first_payload);
            assert_eq!(&disk[page_size..], &second_payload);
            if expect_bounced {
                assert_eq!(bounce_copies.load(Ordering::Relaxed), 1);
            }

            // 2. Read into the RW prefix succeeds and recovers suffix data at offset page_size.
            memory.write_at(0, &vec![0u8; page_size]);
            assert_eq!(
                run_job(read_job(memory.address(), page_size, page_size)),
                Ok(())
            );
            let mut actual = vec![0u8; page_size];
            memory.read_at(0, &mut actual);
            assert_eq!(actual, second_payload);
            if expect_bounced {
                assert_eq!(bounce_copies.load(Ordering::Relaxed), 2);
            }

            // 3. Read into the RO suffix MUST fail cleanly with EFAULT (never SIGSEGV).
            assert_eq!(
                run_job(read_job(memory.address() + page_size, 0, page_size)),
                Err(IoError::Os(libc::EFAULT))
            );
            if expect_bounced {
                assert_eq!(bounce_copies.load(Ordering::Relaxed), 2);
            }
            assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
        };

        // 1. Deterministic bounce-transfer coverage: piece 0 routes via bounce
        //    regardless of host RLIMIT_MEMLOCK or io_uring_register policy, and
        //    we verify both the selected route and exact bounce_copies counts.
        {
            let scratch = ScratchFile::new("deterministic-mixed-rw-ro-bounce");
            let file = DiskFile::create(&scratch.0, (2 * page_size) as u64).unwrap();
            let memory = make_mixed_memory();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let piece_addr = memory.address();
            let ring =
                Ring::with_buffer_registration(&file, &pieces, 2, 2 * page_size, |_, iovecs| {
                    if iovecs[0].iov_base as usize == piece_addr {
                        return Err(io::Error::from_raw_os_error(libc::EFAULT));
                    }
                    Err(io::Error::from_raw_os_error(libc::ENOMEM))
                })
                .unwrap();
            verify_transfers(file, &scratch.0, memory, pieces, ring, true);
        }

        // 2. Real kernel registration probe on the mixed RW/RO VMA: verify that
        //    when the host can register a 2-page RW buffer, the real kernel
        //    rejects the mixed RW/RO piece with EFAULT and selects a bounce route.
        {
            let scratch = ScratchFile::new("real-mixed-rw-ro-vma");
            let file = DiskFile::create(&scratch.0, (2 * page_size) as u64).unwrap();
            let memory = make_mixed_memory();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let two_page_rw_supported = {
                let probe_mem = Memory::map(2 * page_size).unwrap();
                let probe_ring = IoUring::new(2).unwrap();
                let iov = libc::iovec {
                    iov_base: probe_mem.address() as *mut libc::c_void,
                    iov_len: 2 * page_size,
                };
                // SAFETY: `probe_mem` stays mapped for the duration of the probe.
                let ok = unsafe { probe_ring.submitter().register_buffers(&[iov]) }.is_ok();
                if ok {
                    let _ = probe_ring.submitter().unregister_buffers();
                }
                ok
            };
            let ring = Ring::new(&file, &pieces, 2, 2 * page_size).unwrap();
            verify_transfers(
                file,
                &scratch.0,
                memory,
                pieces,
                ring,
                two_page_rw_supported,
            );
        }
    }

    #[test]
    fn smaller_eopnotsupp_piece_does_not_exclude_larger_pinnable_piece() {
        let small_bad = test_iovec(ALIGNMENT, 2 * ALIGNMENT);
        let large_good = test_iovec(16 * ALIGNMENT, 4 * ALIGNMENT);
        let buffers = Buffers::register(
            &[small_bad, large_good],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                // First-page probe of small_bad succeeds; full-piece registration
                // rejects its later page with EOPNOTSUPP.
                if iovecs
                    .iter()
                    .any(|iov| iov.iov_base == small_bad.iov_base && iov.iov_len > ALIGNMENT)
                {
                    return Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::DirectUnfixed, PieceRoute::Fixed(0)]
        );
        assert!(buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn bounce_eligibility_and_lone_bounce_efault_degrade_when_candidates_empty() {
        // 1. All pieces EFAULT + bounce pool EFAULT -> BounceUnfixed (not startup error).
        let input = [test_iovec(ALIGNMENT, PIECE_LEN)];
        let buffers = Buffers::register(
            &input,
            DEPTH,
            MAX_IO_BYTES,
            |_| Err(io::Error::from_raw_os_error(libc::EFAULT)),
            || panic!("no registration succeeded"),
        )
        .unwrap();
        assert_eq!(buffers.piece_routes, [PieceRoute::BounceUnfixed]);
        assert!(!buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_some());

        // 2. Prior bounce_eligible == Some(false) must not be retried when
        //    iteration 2 ends up with zero direct candidates.
        let p0 = test_iovec(ALIGNMENT, PIECE_LEN);
        let p1 = test_iovec(16 * ALIGNMENT, PIECE_LEN);
        let mut bounce_attempts = 0usize;
        let buffers = Buffers::register(
            &[p0, p1],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs.iter().any(|iov| {
                    iov.iov_base == p1.iov_base
                        || (iov.iov_base == p0.iov_base && iov.iov_len > ALIGNMENT)
                }) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                if iovecs
                    .iter()
                    .any(|iov| iov.iov_base != p0.iov_base && iov.iov_base != p1.iov_base)
                {
                    bounce_attempts += 1;
                    return Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(bounce_attempts, 1);
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::BounceUnfixed, PieceRoute::BounceUnfixed]
        );
        assert!(!buffers.registered_fixed);
    }

    #[test]
    fn startup_rollback_releases_bounce_mapping_and_file_when_unregister_fails() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("startup-rollback-bounce-drop");
        let file = Arc::new(DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap());
        let file_lifetime = Arc::downgrade(&file);
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let real_bounce = has_memlock(&[ALIGNMENT]) && kernel_supports_fixed_bounce(1, ALIGNMENT);
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |ring, iovecs| {
                if iovecs[0].iov_base as usize == memory.address() {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                if real_bounce {
                    // SAFETY: ring drops before bounce pool on startup rollback.
                    unsafe { ring.submitter().register_buffers(iovecs) }
                } else {
                    Ok(())
                }
            })
            .unwrap();
        assert!(ring.buffers.registered_fixed);
        let bounce_lifetime = ring
            .buffers
            .bounce_pool
            .as_ref()
            .expect("EFAULT piece allocates bounce pool")
            .lifetime();
        ring.unregister = Some(Box::new(|_| Err(io::Error::from_raw_os_error(libc::EPERM))));
        // Simulate startup rollback before `Ring::run` (zero SQEs ever submitted):
        // Ring closes its fd before dropping BounceMemory's VMA and memfd; any
        // deferred kernel page pins survive until io_uring context teardown.
        drop(ring);
        drop(file);
        assert!(
            bounce_lifetime.upgrade().is_none(),
            "startup rollback must release the BounceMemory object even when explicit unregister fails"
        );
        assert!(
            file_lifetime.upgrade().is_none(),
            "startup rollback must release the DiskFile handle"
        );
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
                assert_eq!(
                    retry
                        .delay(
                            error(libc::EINTR),
                            false,
                            has_pending_sqes,
                            start + interval * SUBMIT_STALL_LIMIT,
                        )
                        .unwrap(),
                    Duration::ZERO
                );
            }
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
        use std::{io::Write, os::unix::net::UnixStream};
        let (mut writer, reader) = UnixStream::pair().unwrap();
        writer.write_all(&[1]).unwrap();

        let error = drain_eventfd(reader.as_raw_fd()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "short eventfd transfer");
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
                [Chunk {
                    job: 0,
                    io_index: 0,
                    direction: Direction::Read,
                    file_offset: 0,
                    address: 0,
                    len: ALIGNMENT,
                    piece: 0,
                }],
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
                route: PieceRoute::DirectUnfixed,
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
    fn transient_enter_error_preserves_sqes_for_the_next_submit() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("transient-enter-error");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x6b; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
        let mut attempts = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            attempts += 1;
            if attempts == 1 {
                return Err(io::Error::from_raw_os_error(libc::EAGAIN));
            }
            ring.submit_and_wait(1)
        }));
        let (executor, _) = ring_executor(&file, &pieces);
        let (tx, rx) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let _file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        assert_eq!(rx.recv_timeout(timeout).unwrap(), Ok(()));
        executor.close(timeout).unwrap();
        let mut actual = vec![0u8; ALIGNMENT];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);
    }

    #[test]
    fn stalled_first_enter_releases_fixed_buffer_leases_as_backend_breakdown() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("stalled-first-enter");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        ring.wait = Some(Box::new(|_, _| {
            Err(io::Error::from_raw_os_error(libc::EIO))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let lease = Arc::new(());
        let weak_lease = Arc::downgrade(&lease);
        executor.retain_until_retired(lease);
        let (tx, rx) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                tx.send(report.outcome).unwrap();
            })
            .unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        assert_eq!(rx.recv_timeout(timeout).unwrap(), Err(IoError::Cancelled));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        drop(executor);
        assert!(weak_lease.upgrade().is_none());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn teardown_retires_consumed_wake_poll_without_submitting_unconsumed_data_sqes() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("consumed-wake-unconsumed-data");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x3e; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let (wake_armed_tx, wake_armed) = mpsc::channel();
        let (fail_next_tx, fail_next) = mpsc::channel();
        let mut calls = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            calls += 1;
            if calls == 1 {
                // First enter submits the PollAdd SQE into the kernel.
                ring.submit()?;
                wake_armed_tx.send(()).unwrap();
                fail_next.recv_timeout(Duration::from_secs(5)).unwrap();
                // Wake poll is now armed and consumed; fail after next push.
                return Err(io::Error::from_raw_os_error(libc::EINTR));
            }
            // Second enter sees unconsumed data SQE pushed beside consumed PollAdd;
            // fail fatally without submitting the data SQE.
            Err(io::Error::from_raw_os_error(libc::EIO))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let lease = Arc::new(());
        let weak_lease = Arc::downgrade(&lease);
        executor.retain_until_retired(lease);
        let file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        wake_armed.recv_timeout(timeout).unwrap();
        let (tx, rx) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                tx.send(report.outcome).unwrap();
            })
            .unwrap();
        fail_next_tx.send(()).unwrap();
        assert_eq!(rx.recv_timeout(timeout).unwrap(), Err(IoError::Cancelled));
        let err = executor.close(timeout).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        drop(executor);
        assert!(weak_lease.upgrade().is_none());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
        // The unconsumed data SQE must never have run into caller memory.
        let mut actual = vec![0u8; ALIGNMENT];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, vec![0u8; ALIGNMENT]);
    }

    #[test]
    fn fatal_enter_publishes_degradation_before_reporting_ready_cqe() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("fatal-enter-ready-cqe");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let payload = vec![0x7a; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, MAX_IO_BYTES).unwrap();
        ring.wait = Some(Box::new(|ring, _| {
            ring.submit_and_wait(2)?;
            Err(io::Error::from_raw_os_error(libc::EIO))
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let callback_shared = shared.clone();
        let (tx, rx) = mpsc::channel();
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                let degraded = callback_shared.queues.lock().degraded();
                let broken = callback_shared.queues.lock().broken();
                tx.send((report.outcome, degraded, broken)).unwrap();
            })
            .unwrap();
        let _file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        assert_eq!(
            rx.recv_timeout(timeout).unwrap(),
            (Ok(()), true, true),
            "ready CQE callback must observe degraded/broken after fatal enter"
        );
        assert_eq!(
            executor.close(timeout).unwrap_err(),
            CloseError::BackendBreakdown
        );
    }

    #[test]
    fn aligned_eof_short_read_with_sibling_failure_reports_both_rows_failed() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("aligned-eof-two-rows");
        let file = DiskFile::create(&scratch.0, (3 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(3 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, 2 * ALIGNMENT).unwrap();
        // Truncate to 1 block so row 0 (2 blocks) gets aligned partial progress
        // at EOF and row 1 (1 block past EOF) returns 0 in the same CQE batch.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap()
            .set_len(ALIGNMENT as u64)
            .unwrap();
        let mut first_wait = true;
        ring.wait = Some(Box::new(move |ring, _| {
            if std::mem::take(&mut first_wait) {
                ring.submit_and_wait(3)
            } else {
                ring.submit_and_wait(1)
            }
        }));
        let (executor, _) = ring_executor(&file, &pieces);
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![
                        Io {
                            file_offset: 0,
                            address: memory.address(),
                            len: 2 * ALIGNMENT,
                        },
                        Io {
                            file_offset: (2 * ALIGNMENT) as u64,
                            address: memory.address() + 2 * ALIGNMENT,
                            len: ALIGNMENT,
                        },
                    ],
                },
                move |report| tx.send(report).unwrap(),
            )
            .unwrap();
        let _file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        let report = rx.recv_timeout(timeout).unwrap();
        assert!(matches!(
            report.outcome,
            Err(IoError::Short { eof: true, .. })
        ));
        assert_eq!(
            report.rows,
            [crate::RowOutcome::Failed, crate::RowOutcome::Failed]
        );
        executor.close(timeout).unwrap();
    }

    #[test]
    fn aligned_short_read_fstat_eio_with_sibling_soft_error_fails_row_and_trips_breaker() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let scratch = ScratchFile::new("aligned-short-fstat-eio");
        let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let rw_len = (2 * ALIGNMENT).max(page_size);
        let file = DiskFile::create(&scratch.0, (rw_len + page_size) as u64).unwrap();
        let memory = Memory::map(page_size + rw_len).unwrap();
        // Make row 0's destination page read-only so reading into it produces a
        // real soft EFAULT (RowOutcome::Skipped, cancels sibling retries, does
        // not trip the breaker) on every filesystem.
        assert_eq!(
            unsafe {
                libc::mprotect(
                    memory.address() as *mut libc::c_void,
                    page_size,
                    libc::PROT_READ,
                )
            },
            0
        );
        let pieces = Pieces::new(&[
            (memory.address(), page_size),
            (memory.address() + page_size, rw_len),
        ])
        .unwrap();
        let mut ring = Ring::new(&file, &pieces, DEPTH, rw_len).unwrap();
        // Truncate to 1 block so row 1 (2 blocks at offset 0) gets a real
        // aligned short read from io_uring while row 0 fails with soft EFAULT.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.0)
            .unwrap()
            .set_len(ALIGNMENT as u64)
            .unwrap();
        ring.short_io_probe = Some(Box::new(|chunk, done| {
            assert_eq!(chunk.io_index, 1);
            assert_eq!(done, ALIGNMENT);
            Err(IoError::Os(libc::EIO))
        }));
        let (executor, _) = ring_executor(&file, &pieces);
        let _file_lifetime = spawn_ring(&executor, file, ring);
        let timeout = Duration::from_secs(10);
        for attempt in 0..4 {
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Read,
                        ios: vec![
                            Io {
                                file_offset: 0,
                                address: memory.address(),
                                len: ALIGNMENT,
                            },
                            Io {
                                file_offset: 0,
                                address: memory.address() + page_size,
                                len: 2 * ALIGNMENT,
                            },
                        ],
                    },
                    move |report| tx.send(report).unwrap(),
                )
                .unwrap();
            let report = rx.recv_timeout(timeout).unwrap();
            assert_eq!(
                report.rows,
                [crate::RowOutcome::Skipped, crate::RowOutcome::Failed],
                "attempt {attempt} must preserve fstat EIO as row failure instead of cancelled retry"
            );
            assert_eq!(executor.degraded(), attempt == 3);
        }
        executor.close(timeout).unwrap();
    }
}
