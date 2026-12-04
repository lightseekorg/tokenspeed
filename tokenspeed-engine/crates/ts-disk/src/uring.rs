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
    memory::{is_range_accessible, BounceMemory},
};

/// The user data of the eventfd poll; data requests use their slot index.
const WAKE_UP: u64 = u64::MAX;

/// Upper bound on transient `EINTR`/`EAGAIN` retries per chunk so a broken
/// device cannot livelock `Executor::close`.
const MAX_TRANSIENT_RETRIES: u8 = 16;

/// Upper bound on `EINTR` retries around io_uring registration / teardown
/// syscalls so continuous signals cannot livelock startup or `Executor::close`.
const MAX_EINTR_RETRIES: usize = 64;

/// Bounded wait interval while a wake poll is armed so a fatal producer-side
/// `eventfd` write failure is observed without stalling indefinitely.
const WAKE_CHECK_TIMEOUT_MS: i32 = 50;
const WAKE_CHECK_TIMEOUT_NS: u32 = 50_000_000;

/// Whether a worker-side `IORING_REGISTER_ENABLE_RINGS` failure indicates a
/// kernel or seccomp policy that permits `io_uring_setup` / `io_uring_enter`
/// without `io_uring_register`, so startup should fall back to an already
/// enabled ring.
pub(crate) fn is_enable_fallback(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::EPERM | libc::ENOSYS | libc::EINVAL)
    )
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
        dispatch::log_error_contained(|| {
            tracing::warn!(
                %error,
                fixed = fixed_count,
                direct_unfixed = buffers.len() - fixed_count - bounce_count,
                bounce_fixed = if bounce_fixed { bounce_count } else { 0 },
                bounce_unfixed = if bounce_fixed { 0 } else { bounce_count },
                "io_uring buffer routes after bulk registration failed"
            );
        });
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
        dispatch::log_error_contained(|| {
            tracing::warn!(
                piece,
                "io_uring O_DIRECT hit EFAULT; staging piece through bounce buffer"
            );
        });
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
    has_submitted: bool,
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
    wake_signal: Option<Box<TestWakeSignal>>,
    #[cfg(test)]
    enable: Option<Box<TestEnable>>,
    #[cfg(test)]
    wait_once: bool,
    #[cfg(test)]
    completion_batch_limit: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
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
type TestWakeSignal = dyn FnMut(&Shared) -> io::Result<()> + Send;

#[cfg(test)]
type TestEnable = dyn FnMut(&IoUring) -> io::Result<()> + Send;

#[cfg(test)]
thread_local! {
    static FORCE_ENABLE_ERROR: std::cell::RefCell<Option<i32>> = const { std::cell::RefCell::new(None) };
}

struct RingTeardown<'a> {
    ring: Option<Ring>,
    requests: Requests,
    shared: &'a Shared,
    completed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StagedSqe {
    WakePoll,
    Data(usize),
}

struct Requests {
    free: Vec<usize>,
    slots: Vec<Option<InFlight>>,
    retries: VecDeque<InFlight>,
    to_issue: Vec<InFlight>,
    staged_sqes: VecDeque<StagedSqe>,
    outcomes: Vec<(Chunk, Result<(), IoError>)>,
    reaped: VecDeque<(u64, i32)>,
    active_completion: Option<(usize, InFlight)>,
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

    fn stop_admission_on_breakdown(&mut self, shared: &Shared) -> dispatch::Finished {
        let unsubmitted = self
            .retries
            .drain(..)
            .chain(self.to_issue.drain(..))
            .map(|inflight| inflight.chunk);
        shared.stop_admission_on_breakdown(unsubmitted)
    }

    /// Reclaim any SQEs that were pushed to the submission queue but not yet
    /// consumed by the kernel, moving their data chunks back to `to_issue` so
    /// breakdown cancels them instead of submitting them during drain.
    fn reclaim_unconsumed_sqes(&mut self, wake_poll_armed: &mut bool) {
        for sqe in self.staged_sqes.drain(..) {
            match sqe {
                StagedSqe::WakePoll => {
                    *wake_poll_armed = false;
                }
                StagedSqe::Data(slot) => {
                    if let Some(inflight) = self.slots[slot].take() {
                        self.to_issue.push(inflight);
                        self.free.push(slot);
                    }
                }
            }
        }
    }

    fn reclaim_reaped(&mut self, wake_poll_armed: &mut bool) {
        if let Some((slot, inflight)) = self.active_completion.take() {
            self.outcomes
                .push((inflight.chunk, Err(IoError::Os(libc::EIO))));
            self.free.push(slot);
        }
        for (user_data, _result) in self.reaped.drain(..) {
            if user_data == WAKE_UP {
                *wake_poll_armed = false;
                continue;
            }
            if let Ok(slot) = usize::try_from(user_data) {
                if let Some(inflight) = self.slots.get_mut(slot).and_then(Option::take) {
                    self.outcomes
                        .push((inflight.chunk, Err(IoError::Os(libc::EIO))));
                    self.free.push(slot);
                }
            }
        }
    }
}

impl Drop for RingTeardown<'_> {
    fn drop(&mut self) {
        let Some(mut ring) = self.ring.take() else {
            return;
        };
        if !self.completed {
            // Reclaim any unconsumed SQEs and already-reaped CQEs (including
            // the one currently being processed) so unconsumed SQEs are
            // cancelled without reaching the kernel and reaped slots return to
            // `free` with a defined failure rather than appearing unretired.
            ring.sync_consumed_sqes(&mut self.requests);
            self.requests
                .reclaim_unconsumed_sqes(&mut ring.wake_poll_armed);
            self.requests.reclaim_reaped(&mut ring.wake_poll_armed);
            let finished = self.requests.break_down(self.shared);
            if let Some(extra) = dispatch::report_catching(finished) {
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        panic = dispatch::panic_message(extra.as_ref()),
                        "disk cancellation callback panicked during ring teardown"
                    );
                });
                dispatch::forget_opaque_panic(extra);
            }
            if self.requests.free.len() < ring.depth {
                if let Err(extra) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ring.drain_inflight(self.shared, &mut self.requests, Vec::new());
                })) {
                    dispatch::log_error_contained(|| {
                        tracing::error!(
                            panic = dispatch::panic_message(extra.as_ref()),
                            "draining in-flight io_uring requests panicked during teardown"
                        );
                    });
                    dispatch::forget_opaque_panic(extra);
                    self.requests.reclaim_reaped(&mut ring.wake_poll_armed);
                }
                let mut drained = Vec::new();
                if !self.requests.outcomes.is_empty() {
                    let mut queues = self.shared.queues.lock();
                    for (chunk, outcome) in self.requests.outcomes.drain(..) {
                        drained.extend(queues.finish(chunk, outcome));
                    }
                }
                self.shared.work.notify_all();
                if let Some(extra) = dispatch::report_catching(drained) {
                    dispatch::log_error_contained(|| {
                        tracing::error!(
                            panic = dispatch::panic_message(extra.as_ref()),
                            "disk completion callback panicked during ring teardown drain"
                        );
                    });
                    dispatch::forget_opaque_panic(extra);
                }
            }
        }
        if self.requests.free.len() < ring.depth {
            // Data SQEs may still reference the caller's memory or the bounce
            // pool. Keep the ring and its buffers alive even during unwinding.
            self.shared.mark_unretired();
            std::mem::forget(ring);
            return;
        }
        if ring.buffers.registered_fixed {
            if ring.wake_poll_armed {
                let eventfd = self
                    .shared
                    .eventfd
                    .as_ref()
                    .expect("the io_uring backend wakes through an eventfd")
                    .as_raw_fd();
                if let Err(error) = ring.retire_wake_poll(self.shared, eventfd) {
                    dispatch::log_error_contained(|| {
                        tracing::error!(%error, "retiring io_uring wake poll during teardown failed");
                    });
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
                    dispatch::log_error_contained(|| {
                        tracing::error!(%error, "unregistering io_uring fixed buffers failed");
                    });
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
                        // Zero SQEs were ever submitted to this ring (for
                        // example, startup rollback after worker spawn or ring
                        // activation failure). Explicit `unregister_buffers` is
                        // the synchronous unpin point; when it fails here,
                        // close the ring fd before dropping the bounce VMA and
                        // memfd so the kernel's page pins hold the backing
                        // shmem pages until deferred io_uring teardown finishes.
                        drop(self.ring.take());
                    }
                    dispatch::log_error_contained(|| {
                        tracing::error!(
                            %error,
                            "unregistering io_uring fixed buffers during Ring drop failed"
                        );
                    });
                }
            }
            self.buffers.registered_fixed = false;
        }
    }
}

fn build_ring_enabled(entries: u32) -> io::Result<(IoUring, bool)> {
    // Linux 5.19..6.0 (or policy fallback when R_DISABLED activation is
    // denied): cooperative task_work without IPI interrupts.
    match IoUring::builder().setup_coop_taskrun().build(entries) {
        Ok(ring) => return Ok((ring, false)),
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {}
        Err(error) => return Err(error),
    }
    Ok((IoUring::new(entries)?, false))
}

fn build_ring(entries: u32, allow_r_disabled: bool) -> io::Result<(IoUring, bool)> {
    if allow_r_disabled {
        // Linux >= 6.1: bind single-issuer ownership when `Ring::run_with_ready`
        // activates on its dedicated worker thread, avoiding cross-thread
        // kernel ring locks.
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
    }
    build_ring_enabled(entries)
}

impl Ring {
    pub(crate) fn new(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
    ) -> io::Result<Self> {
        Self::with_buffer_ops_mode(
            file,
            pieces,
            depth,
            max_io_bytes,
            true,
            |ring, iovecs| {
                // SAFETY: the caller keeps its pieces mapped until close succeeds.
                // The ring owns the bounce pool and drops it after tearing down
                // the ring. If data SQEs are still outstanding it keeps both.
                unsafe { ring.submitter().register_buffers(iovecs) }
            },
            |ring| ring.submitter().unregister_buffers(),
        )
    }

    pub(crate) fn new_enabled(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
    ) -> io::Result<Self> {
        Self::with_buffer_ops_mode(
            file,
            pieces,
            depth,
            max_io_bytes,
            false,
            |ring, iovecs| {
                // SAFETY: the caller keeps its pieces mapped until close succeeds.
                // The ring owns the bounce pool and drops it after tearing down
                // the ring. If data SQEs are still outstanding it keeps both.
                unsafe { ring.submitter().register_buffers(iovecs) }
            },
            |ring| ring.submitter().unregister_buffers(),
        )
    }

    pub(crate) fn is_r_disabled(&self) -> bool {
        self.r_disabled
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

    #[cfg(test)]
    fn with_buffer_ops(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
        unregister: impl FnMut(&IoUring) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::with_buffer_ops_mode(
            file,
            pieces,
            depth,
            max_io_bytes,
            true,
            register,
            unregister,
        )
    }

    fn with_buffer_ops_mode(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        allow_r_disabled: bool,
        mut register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut(&IoUring) -> io::Result<()>,
    ) -> io::Result<Self> {
        /// Owns the never-submitted startup ring and bounce pool in drop order:
        /// zero SQEs have been submitted, explicit `unregister_buffers` is the
        /// synchronous unpin point, and closing `ring` before unmapping
        /// `bounce_pool` ensures any retained page pins keep the backing shmem
        /// pages alive until deferred io_uring teardown completes.
        struct StartupRing {
            ring: Option<IoUring>,
            bounce_pool: Option<BounceMemory>,
        }

        // One entry beyond the data requests for the armed wake-up poll.
        let entries = u32::try_from((depth + 1).next_power_of_two())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        #[cfg_attr(not(test), allow(unused_mut))]
        let (ring, mut r_disabled) = build_ring(entries, allow_r_disabled)?;
        #[cfg(test)]
        let forced_enable = if allow_r_disabled {
            FORCE_ENABLE_ERROR.with(|slot| slot.borrow_mut().take())
        } else {
            None
        };
        #[cfg(test)]
        if forced_enable.is_some() {
            r_disabled = true;
        }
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
            has_submitted: false,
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
            wake_signal: None,
            #[cfg(test)]
            enable: forced_enable.map(|errno| {
                Box::new(move |_: &IoUring| Err(io::Error::from_raw_os_error(errno)))
                    as Box<TestEnable>
            }),
            #[cfg(test)]
            wait_once: false,
            #[cfg(test)]
            completion_batch_limit: None,
        })
    }

    fn raw_ring(&self) -> &IoUring {
        self.ring.as_ref().expect("ring open")
    }

    fn enable_ring(&mut self) -> io::Result<()> {
        let ring = self.ring.as_ref().expect("ring open");
        #[cfg(test)]
        if let Some(enable) = &mut self.enable {
            return retry_eintr(|| enable(ring));
        }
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

    fn signal_wake(&mut self, shared: &Shared) -> io::Result<()> {
        #[cfg(test)]
        if let Some(wake_signal) = &mut self.wake_signal {
            return wake_signal(shared);
        }
        shared.try_wake()
    }

    fn sync_consumed_sqes(&mut self, requests: &mut Requests) {
        let remaining = self.ring.as_mut().expect("ring open").submission().len();
        let consumed = requests.staged_sqes.len().saturating_sub(remaining);
        requests.staged_sqes.drain(..consumed);
    }

    pub(crate) fn run_with_ready(
        mut self,
        shared: &Shared,
        ready: Option<std::sync::mpsc::SyncSender<io::Result<()>>>,
    ) {
        if self.r_disabled {
            match self.enable_ring() {
                Ok(()) => {
                    self.r_disabled = false;
                    if let Some(ready) = ready {
                        let _ = ready.send(Ok(()));
                    }
                }
                Err(error) => {
                    let raw = error.raw_os_error();
                    let kind = error.kind();
                    // Zero SQEs have been submitted; drop the ring cleanly
                    // before notifying startup so fallback/rollback observes
                    // released ring and bounce resources.
                    drop(self);
                    if let Some(ready) = ready {
                        let forwarded = raw.map_or_else(
                            || io::Error::new(kind, "enabling io_uring failed"),
                            io::Error::from_raw_os_error,
                        );
                        let _ = ready.send(Err(forwarded));
                    } else {
                        dispatch::log_error_contained(|| {
                            tracing::error!(%error, "enabling io_uring failed");
                        });
                        let finished = shared.break_down([], []);
                        if let Some(payload) = dispatch::report_catching(finished) {
                            std::panic::resume_unwind(payload);
                        }
                    }
                    return;
                }
            }
        } else if let Some(ready) = ready {
            let _ = ready.send(Ok(()));
        }
        self.run(shared);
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
                    staged_sqes: VecDeque::with_capacity(depth + 1),
                    outcomes: Vec::with_capacity(depth),
                    reaped: VecDeque::with_capacity(depth + 1),
                    active_completion: None,
                },
                shared,
                completed: false,
            };
            let ring = teardown.ring.as_mut().expect("the worker owns its ring");
            let panic_payload = match ring.run_worker(shared, &mut teardown.requests) {
                Ok(payload) => payload,
                Err(error) => {
                    dispatch::log_error_contained(|| {
                        tracing::error!(%error, "io_uring broke down");
                    });
                    ring.sync_consumed_sqes(&mut teardown.requests);
                    teardown
                        .requests
                        .reclaim_unconsumed_sqes(&mut ring.wake_poll_armed);
                    dispatch::report_catching(teardown.requests.break_down(shared))
                }
            };
            teardown.completed = true;
            panic_payload
        };
        if let Some(payload) = callback_panic {
            std::panic::resume_unwind(payload);
        }
    }

    fn retire_wake_poll(&mut self, shared: &Shared, eventfd: RawFd) -> io::Result<()> {
        let mut signalled = false;
        let mut retries = 0usize;
        while self.wake_poll_armed {
            if self.reap_completions_for_wake(eventfd)? {
                return Ok(());
            }
            if !signalled {
                // Signal the level-triggered eventfd so the armed PollAdd fires
                // and retires before IORING_UNREGISTER_BUFFERS (Linux 5.10).
                // If signalling fails, reap any already-posted CQE once and
                // return the error instead of blocking indefinitely in enter.
                if let Err(error) = self.signal_wake(shared) {
                    if self.reap_completions_for_wake(eventfd)? {
                        return Ok(());
                    }
                    return Err(error);
                }
                signalled = true;
            }
            match self.wait_for_completions() {
                Ok(submitted) => {
                    if self.reap_completions_for_wake(eventfd)? {
                        return Ok(());
                    }
                    if submitted > 0 && retries < MAX_EINTR_RETRIES {
                        retries += 1;
                        continue;
                    }
                    return Err(io::Error::from_raw_os_error(libc::EIO));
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

    fn reap_completions_for_wake(&mut self, eventfd: RawFd) -> io::Result<bool> {
        for (user_data, result) in self.reap_completions() {
            if user_data == WAKE_UP {
                self.wake_poll_armed = false;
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
        loop {
            if shared.wake_failed() {
                return self.handle_wake_breakdown(
                    shared,
                    requests,
                    Vec::new(),
                    shared.wake_failure_error(),
                );
            }
            let Requests {
                free,
                slots,
                retries,
                to_issue,
                staged_sqes,
                outcomes,
                ..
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
                let closing = queues.closing();
                let stop = closing
                    && queues.drained()
                    && retries.is_empty()
                    && to_issue.is_empty()
                    && free.len() == self.depth;
                (closing, stop)
            };
            if let Some(payload) = dispatch::report_catching(cancelled) {
                return Ok(Some(
                    self.drain_on_callback_panic(shared, requests, payload),
                ));
            }
            if stop {
                requests.reclaim_unconsumed_sqes(&mut self.wake_poll_armed);
                if self.wake_poll_armed {
                    self.retire_wake_poll(shared, eventfd)?;
                }
                return Ok(None);
            }
            // Stage bounced writes via fault-safe memfd copy (and evaluate any
            // test request_range hook) before touching the SQ or consuming
            // slots, keeping all unsubmitted chunks in `to_issue` so a panic in
            // staging still lets RingTeardown cancel every unsubmitted job.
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
                        finished.extend(queues.finish(chunk, outcome));
                    }
                }
                shared.work.notify_all();
                if let Some(payload) = dispatch::report_catching(finished) {
                    return Ok(Some(
                        self.drain_on_callback_panic(shared, requests, payload),
                    ));
                }
                if to_issue.is_empty() {
                    continue;
                }
            }
            {
                let mut submission = self.ring.as_mut().expect("ring open").submission();
                if !self.wake_poll_armed && !closing && !submission.is_full() {
                    // POLLIN is level-triggered. A producer that signals
                    // after the queue check still wakes this poll. Never arm a
                    // new wake poll after closing is observed: no further work
                    // can arrive, and Linux 5.10 buffer unregistration waits
                    // for pending ring requests including PollAdd.
                    let poll = opcode::PollAdd::new(types::Fd(eventfd), libc::POLLIN as _)
                        .build()
                        .user_data(WAKE_UP);
                    // SAFETY: Shared owns the fd and the poll has no write buffer.
                    unsafe { submission.push(&poll) }.expect("the ring has room for the wake-up");
                    staged_sqes.push_back(StagedSqe::WakePoll);
                    self.wake_poll_armed = true;
                    self.has_submitted = true;
                }
                for ((&inflight, &(address, remaining)), &slot) in to_issue
                    .iter()
                    .zip(staged_addresses.iter())
                    .zip(free.iter().rev())
                {
                    let req = request(self.fd, inflight, address, remaining).user_data(slot as u64);
                    // SAFETY: the chunk (or bounce slot) stays mapped; its slot
                    // keeps it until it completes.
                    unsafe { submission.push(&req) }.expect("the ring has an entry for every slot");
                    staged_sqes.push_back(StagedSqe::Data(slot));
                    self.has_submitted = true;
                }
            }
            // Without SQPOLL, the kernel can't see these SQEs until we enter;
            // `staged_sqes` tracks which entries are still unconsumed so a
            // breakdown after a partial submit cancels them without issuing.
            for inflight in to_issue.drain(..) {
                let slot = free.pop().expect("free slot reserved for to_issue");
                slots[slot] = Some(inflight);
            }
            self.has_submitted = true;
            let wait_result = self.submit_and_wait(self.wake_poll_armed);
            self.sync_consumed_sqes(requests);
            if let Err(error) = wait_result {
                // Interrupted, CQ busy, or bounded wake-check timeout: reap first.
                if !matches!(
                    error.raw_os_error(),
                    Some(libc::EINTR | libc::EBUSY | libc::ETIME)
                ) {
                    return Err(error);
                }
            }
            requests.reaped.extend(self.reap_completions());
            #[cfg(test)]
            requests.reaped.extend(self.injected_completion.take());
            let mut wake_error = None;
            requests.reaped.retain(|&(user_data, result)| {
                if user_data != WAKE_UP {
                    return true;
                }
                self.wake_poll_armed = false;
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
            if wake_error.is_none() && shared.wake_failed() {
                wake_error = Some(shared.wake_failure_error());
            }
            if let Some(error) = wake_error {
                let pending: Vec<_> = requests.reaped.drain(..).collect();
                return self.handle_wake_breakdown(shared, requests, pending, error);
            }
            while let Some((user_data, result)) = requests.reaped.pop_front() {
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
                let _ = requests.active_completion.take();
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
            if let Some(payload) = dispatch::report_catching(finished) {
                return Ok(Some(
                    self.drain_on_callback_panic(shared, requests, payload),
                ));
            }
        }
    }

    fn handle_wake_breakdown(
        &mut self,
        shared: &Shared,
        requests: &mut Requests,
        pending: Vec<(u64, i32)>,
        error: io::Error,
    ) -> io::Result<Option<Box<dyn std::any::Any + Send>>> {
        // Reclaim any SQEs the kernel has not consumed yet so they cancel
        // cleanly and are never submitted while draining already-consumed I/O.
        requests.reclaim_unconsumed_sqes(&mut self.wake_poll_armed);
        // Publish backend breakdown and close admission before waiting on
        // already-consumed data CQEs so new submissions immediately fail with
        // Closed while already-issued chunks retain their results.
        let cancelled = requests.stop_admission_on_breakdown(shared);
        let mut callback_panic = dispatch::report_catching(cancelled);
        self.drain_inflight(shared, requests, pending);
        let mut drained = Vec::new();
        if !requests.outcomes.is_empty() {
            let mut queues = shared.queues.lock();
            for (chunk, outcome) in requests.outcomes.drain(..) {
                drained.extend(queues.finish(chunk, outcome));
            }
        }
        shared.work.notify_all();
        if let Some(extra) = dispatch::report_catching(drained) {
            if callback_panic.is_none() {
                callback_panic = Some(extra);
            } else {
                dispatch::log_error_contained(|| {
                    tracing::error!(
                        panic = dispatch::panic_message(extra.as_ref()),
                        "additional disk completion callback panicked while draining after wake failure"
                    );
                });
                dispatch::forget_opaque_panic(extra);
            }
        }
        if let Some(payload) = callback_panic {
            dispatch::log_error_contained(|| {
                tracing::error!(%error, "io_uring broke down");
            });
            return Ok(Some(payload));
        }
        Err(error)
    }

    fn drain_on_callback_panic(
        &mut self,
        shared: &Shared,
        requests: &mut Requests,
        first_panic: Box<dyn std::any::Any + Send>,
    ) -> Box<dyn std::any::Any + Send> {
        // Reclaim unconsumed SQEs before closing admission and draining so
        // staged requests that the kernel never consumed are cancelled instead
        // of submitted during drain.
        requests.reclaim_unconsumed_sqes(&mut self.wake_poll_armed);
        // Close admission and cancel queued/unsubmitted work first, then drain
        // any already-consumed kernel data SQEs so healthy sibling requests
        // complete and the ring/file/leases can retire cleanly.
        let cancelled = requests.break_down(shared);
        if let Some(extra) = dispatch::report_catching(cancelled) {
            dispatch::log_error_contained(|| {
                tracing::error!(
                    panic = dispatch::panic_message(extra.as_ref()),
                    "additional disk cancellation callback panicked after callback panic"
                );
            });
            dispatch::forget_opaque_panic(extra);
        }
        self.drain_inflight(shared, requests, Vec::new());
        let mut drained = Vec::new();
        if !requests.outcomes.is_empty() {
            let mut queues = shared.queues.lock();
            for (chunk, outcome) in requests.outcomes.drain(..) {
                drained.extend(queues.finish(chunk, outcome));
            }
        }
        shared.work.notify_all();
        if let Some(extra) = dispatch::report_catching(drained) {
            dispatch::log_error_contained(|| {
                tracing::error!(
                    panic = dispatch::panic_message(extra.as_ref()),
                    "additional disk completion callback panicked while draining after callback panic"
                );
            });
            dispatch::forget_opaque_panic(extra);
        }
        first_panic
    }

    fn drain_inflight(
        &mut self,
        shared: &Shared,
        requests: &mut Requests,
        completions: Vec<(u64, i32)>,
    ) {
        // Data already in the ring can complete independently of the wake poll
        // or a sibling callback panic. Leave pending retries for break_down.
        requests.reaped.extend(completions);
        let mut retries = 0usize;
        while requests.free.len() < self.depth {
            let mut interrupted = false;
            let mut submitted = 0usize;
            if requests.reaped.is_empty() {
                requests.reaped.extend(self.reap_completions());
                if requests.reaped.is_empty() {
                    match self.wait_for_completions() {
                        Ok(n) => submitted = n,
                        Err(error) => match error.raw_os_error() {
                            Some(libc::EINTR | libc::EBUSY) => {
                                retries += 1;
                                if retries > MAX_EINTR_RETRIES {
                                    break;
                                }
                                interrupted = true;
                            }
                            _ => break,
                        },
                    }
                    requests.reaped.extend(self.reap_completions());
                }
            }
            let mut reaped_any = false;
            while let Some((user_data, result)) = requests.reaped.pop_front() {
                reaped_any = true;
                if user_data == WAKE_UP {
                    self.wake_poll_armed = false;
                    continue;
                }
                let (slot, inflight) =
                    self.take_data_completion(shared, requests, user_data, result);
                let outcome = self.data_outcome(slot, inflight, result);
                let _ = requests.active_completion.take();
                requests.outcomes.push((inflight.chunk, outcome));
                requests.free.push(slot);
            }
            if reaped_any {
                retries = 0;
            } else if submitted > 0 && retries < MAX_EINTR_RETRIES {
                retries += 1;
            } else if !interrupted {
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
        // Track the taken slot on `requests` before invoking any hook or
        // outcome helper so an unwind cannot lose it.
        requests.active_completion = Some((slot, inflight));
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
            let pool = self
                .buffers
                .bounce_pool
                .as_ref()
                .expect("bounce routes have a pool");
            pool.copy_to_caller(
                slot * self.max_io_bytes,
                inflight.chunk.address + inflight.done,
                n,
            )
            .map_err(IoError::Os)?;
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
        let completions = self.ring.as_mut().expect("ring open").completion();
        #[cfg(test)]
        let limit = self
            .completion_batch_limit
            .as_ref()
            .map_or(self.completion_batch_size, |limit| {
                limit.load(std::sync::atomic::Ordering::Acquire)
            });
        #[cfg(test)]
        let completions = completions.take(limit);
        completions
            .map(|completion| (completion.user_data(), completion.result()))
            .collect()
    }

    fn submit_and_wait(&mut self, bounded: bool) -> io::Result<usize> {
        #[cfg(test)]
        {
            if self.wait_once {
                if let Some(mut wait) = self.wait.take() {
                    let ring = self.ring.as_ref().expect("ring open");
                    return wait(ring, &mut self.completion_batch_size);
                }
            }
            if let Some(wait) = &mut self.wait {
                let ring = self.ring.as_ref().expect("ring open");
                return wait(ring, &mut self.completion_batch_size);
            }
        }
        let ring = self.ring.as_ref().expect("ring open");
        if !bounded {
            return ring.submit_and_wait(1);
        }
        if ring.params().is_feature_ext_arg() {
            let ts = types::Timespec::new().nsec(WAKE_CHECK_TIMEOUT_NS);
            let args = types::SubmitArgs::new().timespec(&ts);
            return ring.submitter().submit_with_args(1, &args);
        }
        // Linux <= 5.10 lacks IORING_FEAT_EXT_ARG (and never uses COOP_TASKRUN
        // or DEFER_TASKRUN): submit staged SQEs non-blockingly and bound the
        // wait via poll(2) on the ring fd when no CQE is ready yet.
        let submitted = ring.submit()?;
        if !self
            .ring
            .as_mut()
            .expect("ring open")
            .completion()
            .is_empty()
        {
            return Ok(submitted);
        }
        let ring_fd = self.raw_ring().as_raw_fd();
        let mut pfd = libc::pollfd {
            fd: ring_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` points to a valid 1-element pollfd for this owned ring fd.
        let polled = unsafe { libc::poll(&mut pfd, 1, WAKE_CHECK_TIMEOUT_MS) };
        if polled < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(submitted)
    }

    fn wait_for_completions(&mut self) -> io::Result<usize> {
        #[cfg(test)]
        if let Some(wait) = &mut self.wait {
            let ring = self.ring.as_ref().expect("ring open");
            return wait(ring, &mut self.completion_batch_size);
        }
        let ring = self.ring.as_ref().expect("ring open");
        // SAFETY: passing to_submit=0 with GETEVENTS waits strictly for
        // completions of already-consumed SQEs without submitting any
        // unconsumed entries left in the SQ ring.
        unsafe {
            ring.submitter().enter::<libc::sigset_t>(
                0,
                1,
                io_uring::EnterFlags::GETEVENTS.bits(),
                None,
            )
        }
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
        executor::{
            new_eventfd, Backend, CloseError, Executor, ExecutorConfig, Io, Job, JobReport,
            SubmitError,
        },
        memory::Memory,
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
            let Ok((probe_ring, _)) = build_ring(entries, true) else {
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
    fn completion_callback_panic_drains_outstanding_data_and_retires_cleanly() {
        let scratch = ScratchFile::new("inflight-panic-drain");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        // Leave the second data SQE occupied when the first callback runs.
        ring.completion_batch_size = 1;
        let (executor, shared) = ring_executor(&file, &pieces);
        let (callback_tx, callback) = mpsc::channel();
        let panicked_first = Arc::new(std::sync::atomic::AtomicBool::new(false));
        for (idx, offset) in [0, ALIGNMENT].into_iter().enumerate() {
            let callback_tx = callback_tx.clone();
            let panicked_first = panicked_first.clone();
            executor
                .submit(
                    read_job(memory.address() + offset, offset, ALIGNMENT),
                    move |report| {
                        callback_tx.send((idx, report.outcome)).unwrap();
                        if !panicked_first.swap(true, std::sync::atomic::Ordering::SeqCst) {
                            panic!("injected completion callback panic");
                        }
                    },
                )
                .unwrap();
        }
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        let first = callback.recv_timeout(Duration::from_secs(10)).unwrap();
        let second = callback.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_ne!(first.0, second.0);
        // The first completion reported Ok(()) before panicking; the second
        // already-submitted read was drained after break_down() closed queues,
        // so its callback ran (with Cancelled) and all ring/file resources retired.
        assert_eq!(first.1, Ok(()));
        assert_eq!(second.1, Err(IoError::Cancelled));
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn completion_callback_panic_marks_unretired_when_sibling_drain_fails() {
        let scratch = ScratchFile::new("inflight-panic-drain-fail");
        let file = DiskFile::create(&scratch.0, MAX_IO_BYTES as u64).unwrap();
        let memory = Memory::map(MAX_IO_BYTES).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let batch_limit = Arc::new(std::sync::atomic::AtomicUsize::new(1));
        ring.completion_batch_limit = Some(batch_limit.clone());
        let first_panicked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fail_wait = first_panicked.clone();
        ring.wait = Some(Box::new(move |ring, _| {
            if fail_wait.load(std::sync::atomic::Ordering::SeqCst) {
                // Fail draining the second already-consumed SQE after callback 0 panics.
                return Err(io::Error::from_raw_os_error(libc::EIO));
            }
            // Submit all staged SQEs (PollAdd + both reads) so read 1 is truly
            // consumed by the kernel while `batch_limit` withholds its CQE until
            // `drain_inflight` enters our injected EIO branch above.
            ring.submit_and_wait(1)
        }));
        let (executor, shared) = ring_executor(&file, &pieces);
        let lease = Arc::new(());
        let lease_lifetime = Arc::downgrade(&lease);
        executor.retain_until_retired(lease);
        let (callback_tx, callback) = mpsc::channel();
        for offset in [0, ALIGNMENT] {
            let callback_tx = callback_tx.clone();
            let first_panicked = first_panicked.clone();
            let batch_limit = batch_limit.clone();
            executor
                .submit(
                    read_job(memory.address() + offset, offset, ALIGNMENT),
                    move |report| {
                        batch_limit.store(0, std::sync::atomic::Ordering::Release);
                        first_panicked.store(true, std::sync::atomic::Ordering::SeqCst);
                        callback_tx.send(report.outcome).unwrap();
                        panic!("injected completion callback panic");
                    },
                )
                .unwrap();
        }
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);
        assert_eq!(
            callback.recv_timeout(Duration::from_secs(10)).unwrap(),
            Ok(())
        );
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_memory_safe_to_unmap());
        assert!(shared.unretired());
        assert!(ring_lifetime.upgrade().is_some());
        assert!(file_lifetime.upgrade().is_some());
        assert!(lease_lifetime.upgrade().is_some());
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
        //    when the host can register a 1-page RW buffer, the real kernel
        //    rejects the mixed RW/RO piece with EFAULT and selects a bounce route.
        {
            let scratch = ScratchFile::new("real-mixed-rw-ro-vma");
            let file = DiskFile::create(&scratch.0, (2 * page_size) as u64).unwrap();
            let memory = make_mixed_memory();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let single_rw_supported = {
                let probe_ring = IoUring::new(2).unwrap();
                let iov = libc::iovec {
                    iov_base: memory.address() as *mut libc::c_void,
                    iov_len: page_size,
                };
                // SAFETY: `memory` stays mapped for the duration of the probe.
                let ok = unsafe { probe_ring.submitter().register_buffers(&[iov]) }.is_ok();
                if ok {
                    let _ = probe_ring.submitter().unregister_buffers();
                }
                ok
            };
            let ring = Ring::new(&file, &pieces, 2, 2 * page_size).unwrap();
            verify_transfers(file, &scratch.0, memory, pieces, ring, single_rw_supported);
        }
    }

    #[test]
    fn secondary_blocking_panic_payload_does_not_deadlock_sibling_retirement() {
        struct BlockingDrop {
            wait_for_sibling: mpsc::Receiver<()>,
        }
        impl Drop for BlockingDrop {
            fn drop(&mut self) {
                let _ = self.wait_for_sibling.recv();
            }
        }

        let scratch = ScratchFile::new("secondary-blocking-panic");
        let file = DiskFile::create(&scratch.0, (3 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(3 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = Ring::with_buffer_registration(&file, &pieces, 3, ALIGNMENT, |_, _| {
            Err(io::Error::from_raw_os_error(libc::ENOMEM))
        })
        .unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        // Submit all 4 staged SQEs (PollAdd + 3 reads) on wait #1, reaping 2
        // data CQEs in the first batch while leaving read 2 already consumed in
        // the kernel to be drained by drain_on_callback_panic.
        ring.completion_batch_size = 2;
        let mut waits = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            waits += 1;
            if waits == 1 {
                return ring.submit_and_wait(2);
            }
            ring.submit_and_wait(1)
        }));
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 3,
                write_depth: 1,
            },
            Some(new_eventfd().unwrap()),
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
        let (sibling_tx, sibling_rx) = mpsc::channel();
        let (third_done_tx, third_done_rx) = mpsc::channel();
        let sibling_rx = Arc::new(parking_lot::Mutex::new(Some(sibling_rx)));
        let first_panic = Arc::new(std::sync::atomic::AtomicBool::new(false));
        for idx in 0..2 {
            let first_panic = first_panic.clone();
            let sibling_rx = sibling_rx.clone();
            executor
                .submit(
                    read_job(
                        memory.address() + idx * ALIGNMENT,
                        idx * ALIGNMENT,
                        ALIGNMENT,
                    ),
                    move |_| {
                        // Whichever callback runs first panics with a string;
                        // whichever runs second always panics with BlockingDrop
                        // so secondary-payload disposal is exercised regardless
                        // of CQE completion order.
                        if first_panic.swap(true, Ordering::SeqCst) {
                            let wait_for_sibling = sibling_rx
                                .lock()
                                .take()
                                .expect("second panicking callback takes BlockingDrop");
                            std::panic::panic_any(BlockingDrop { wait_for_sibling });
                        }
                        panic!("first panic");
                    },
                )
                .unwrap();
        }
        executor
            .submit(
                read_job(memory.address() + 2 * ALIGNMENT, 2 * ALIGNMENT, ALIGNMENT),
                move |report| {
                    let _ = sibling_tx.send(());
                    third_done_tx.send(report.outcome).unwrap();
                },
            )
            .unwrap();
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);

        // Read 2 must be drained and report even though both read 0 and read 1
        // panicked in the same batch with a BlockingDrop payload.
        assert_eq!(
            third_done_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(IoError::Cancelled)
        );
        assert!(
            sibling_rx.lock().is_none(),
            "secondary BlockingDrop panic payload must have been raised"
        );
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::WorkerPanic);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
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
    fn demotion_tracing_panic_and_mid_batch_unwind_retire_reaped_and_inflight_cqes() {
        struct PanicOnWarnSubscriber;
        impl tracing::Subscriber for PanicOnWarnSubscriber {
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
                if *event.metadata().level() == tracing::Level::WARN {
                    panic!("injected tracing warn panic");
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        // 1. Tracing subscriber panicking during demote_to_bounce is contained
        //    so both the demoted request and its sibling CQE complete cleanly.
        {
            let scratch = ScratchFile::new("demote-tracing-panic");
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let memory = Memory::map(2 * ALIGNMENT).unwrap();
            let expected = vec![0x5au8; 2 * ALIGNMENT];
            std::fs::write(&scratch.0, &expected).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring = unfixed_ring(&file, &pieces, false);
            let mut injected = false;
            ring.request_range = Some(Box::new(move |inflight, address, len| {
                if !injected && inflight.chunk.file_offset == 0 && !inflight.route.bounced() {
                    injected = true;
                    // Force a real O_DIRECT EFAULT on an accessible range by
                    // passing an unmapped address for the first unfixed attempt.
                    (0, len)
                } else {
                    (address, len)
                }
            }));
            let (executor, shared) = ring_executor(&file, &pieces);
            let (tx, rx) = mpsc::channel();
            for offset in [0, ALIGNMENT] {
                let tx = tx.clone();
                executor
                    .submit(
                        read_job(memory.address() + offset, offset, ALIGNMENT),
                        move |report| tx.send((offset, report.outcome)).unwrap(),
                    )
                    .unwrap();
            }
            let file = Arc::new(file);
            executor
                .spawn("ts-disk-uring-panic-subscriber".to_owned(), move |shared| {
                    let _file = file;
                    tracing::subscriber::with_default(PanicOnWarnSubscriber, || {
                        ring.run(shared);
                    });
                })
                .unwrap();
            let mut results = [
                rx.recv_timeout(Duration::from_secs(10)).unwrap(),
                rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            ];
            results.sort_by_key(|(off, _)| *off);
            assert_eq!(results, [(0, Ok(())), (ALIGNMENT, Ok(()))]);
            let mut actual = vec![0u8; 2 * ALIGNMENT];
            memory.read_at(0, &mut actual);
            assert_eq!(actual, expected);
            assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
            assert!(!shared.unretired());
        }

        // 2. Even if an unwind happens mid-batch during CQE processing while a
        //    sibling CQE is already reaped and a 3rd SQE is still in the ring,
        //    RingTeardown finishes all reaped chunks and drains the 3rd SQE.
        {
            let scratch = ScratchFile::new("mid-batch-unwind");
            let file = DiskFile::create(&scratch.0, (3 * ALIGNMENT) as u64).unwrap();
            let memory = Memory::map(3 * ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring = Ring::with_buffer_registration(&file, &pieces, 3, ALIGNMENT, |_, _| {
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            })
            .unwrap();
            let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
            ring.completion_batch_size = 2;
            let mut waits = 0usize;
            ring.wait = Some(Box::new(move |ring, _| {
                waits += 1;
                if waits == 1 {
                    // Submit all 4 staged SQEs (PollAdd + 3 reads) and reap 2
                    // CQEs together while read 2 remains consumed in the kernel
                    // for RingTeardown::drop to drain.
                    return ring.submit_and_wait(2);
                }
                ring.submit_and_wait(1)
            }));
            let panicked_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let p = panicked_once.clone();
            ring.on_completion = Some(Box::new(move |_, _, _| {
                if !p.swap(true, Ordering::SeqCst) {
                    panic!("injected mid-batch CQE processing panic");
                }
            }));
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: 3,
                    write_depth: 1,
                },
                Some(new_eventfd().unwrap()),
            ));
            let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
            let (tx, rx) = mpsc::channel();
            for idx in 0..3 {
                let tx = tx.clone();
                executor
                    .submit(
                        read_job(
                            memory.address() + idx * ALIGNMENT,
                            idx * ALIGNMENT,
                            ALIGNMENT,
                        ),
                        move |report| tx.send((idx, report.outcome)).unwrap(),
                    )
                    .unwrap();
            }
            drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);
            let mut reported = Vec::new();
            for _ in 0..3 {
                reported.push(rx.recv_timeout(Duration::from_secs(10)).unwrap());
            }
            reported.sort_by_key(|(idx, _)| *idx);
            assert_eq!(reported.len(), 3);
            assert!(reported.iter().all(|(_, outcome)| outcome.is_err()));
            let err = executor.close(Duration::from_secs(10)).unwrap_err();
            assert_eq!(err, CloseError::WorkerPanic);
            assert!(err.is_memory_safe_to_unmap());
            assert!(!shared.unretired());
            assert!(ring_lifetime.upgrade().is_none());
            assert!(file_lifetime.upgrade().is_none());
        }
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
    fn retire_wake_poll_signal_failure_skips_unregister_and_marks_unretired() {
        let scratch = ScratchFile::new("retire-wake-signal-fail");
        let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
        let memory = Memory::map(ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring =
            Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |_, _| Ok(())).unwrap();
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let unregistered = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let u = unregistered.clone();
        ring.unregister = Some(Box::new(move |_| {
            u.store(true, Ordering::SeqCst);
            Ok(())
        }));
        let mut waits = 0usize;
        ring.wait = Some(Box::new(move |ring, _| {
            waits += 1;
            if waits == 1 {
                // Submit PollAdd into the kernel so it is genuinely armed,
                // then break down so retire_wake_poll must call signal_wake.
                let _ = ring.submit();
                return Err(io::Error::from_raw_os_error(libc::EIO));
            }
            panic!(
                "retire_wake_poll must not block in wait_for_completions after wake signal fails"
            );
        }));
        ring.wake_signal = Some(Box::new(|_| Err(io::Error::from_raw_os_error(libc::EPERM))));
        let (executor, shared) = ring_executor(&file, &pieces);
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        // Fail eventfd writes on Shared too so break_down()'s wake cannot
        // prematurely fire the armed PollAdd before retire_wake_poll runs.
        shared.set_fail_wake_errno(libc::EPERM);
        let file_lifetime = spawn_ring(&executor, file, ring);
        wait_for_breakdown(&shared);
        let started = Instant::now();
        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(err, CloseError::Unretired);
        assert!(!err.is_memory_safe_to_unmap());
        assert!(!unregistered.load(Ordering::SeqCst));
        assert!(shared.unretired());
        assert!(ring_lifetime.upgrade().is_some());
        assert!(file_lifetime.upgrade().is_some());
        std::mem::forget(memory);
    }

    #[test]
    fn retire_wake_poll_and_drain_inflight_retry_on_submitted_without_cqe() {
        // 1. retire_wake_poll retries when submit_and_wait returns Ok(1) with 0 CQEs.
        {
            let scratch = ScratchFile::new("retire-wake-submitted-retry");
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let memory = Memory::map(ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring =
                Ring::with_buffer_registration(&file, &pieces, 1, ALIGNMENT, |_, _| Ok(()))
                    .unwrap();
            let unregistered = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let u = unregistered.clone();
            ring.unregister = Some(Box::new(move |_| {
                u.store(true, Ordering::SeqCst);
                Ok(())
            }));
            let wait_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let wait_calls_hook = wait_calls.clone();
            ring.wait = Some(Box::new(move |ring, completion_batch_size| {
                let call = wait_calls_hook.fetch_add(1, Ordering::SeqCst) + 1;
                match call {
                    1 => {
                        // Submit PollAdd to the kernel and suppress CQE reaping
                        // across breakdown so retire_wake_poll enters wait #2.
                        *completion_batch_size = 0;
                        let _ = ring.submit();
                        Err(io::Error::from_raw_os_error(libc::EIO))
                    }
                    2 => {
                        // First retire_wake_poll enter returns Ok(1) while
                        // suppressing CQE visibility so the retry branch must
                        // run and reach wait #3.
                        *completion_batch_size = 0;
                        Ok(1)
                    }
                    _ => {
                        *completion_batch_size = usize::MAX;
                        // SAFETY: completion-only wait for the already-consumed PollAdd.
                        unsafe {
                            ring.submitter().enter::<libc::sigset_t>(
                                0,
                                1,
                                io_uring::EnterFlags::GETEVENTS.bits(),
                                None,
                            )
                        }
                    }
                }
            }));
            let (executor, shared) = ring_executor(&file, &pieces);
            drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);
            wait_for_breakdown(&shared);
            let err = executor.close(Duration::from_secs(10)).unwrap_err();
            assert_eq!(err, CloseError::BackendBreakdown);
            assert!(err.is_memory_safe_to_unmap());
            assert!(unregistered.load(Ordering::SeqCst));
            assert!(
                wait_calls.load(Ordering::SeqCst) >= 3,
                "retire_wake_poll must retry after Ok(submitted > 0) with zero CQEs"
            );
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
        }

        // 2. drain_inflight retries when wait_for_completions returns Ok(1) with 0 CQEs.
        {
            let scratch = ScratchFile::new("drain-inflight-submitted-retry");
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            let memory = Memory::map(2 * ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring = unfixed_ring(&file, &pieces, false);
            let batch_limit = Arc::new(std::sync::atomic::AtomicUsize::new(1));
            ring.completion_batch_limit = Some(batch_limit.clone());
            let wait_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let wait_calls_hook = wait_calls.clone();
            let wait_limit = batch_limit.clone();
            ring.wait = Some(Box::new(move |ring, _| {
                let call = wait_calls_hook.fetch_add(1, Ordering::SeqCst) + 1;
                match call {
                    1 => {
                        // Submit all 3 staged SQEs (PollAdd + 2 reads) and reap 1 CQE.
                        ring.submit_and_wait(1)
                    }
                    2 => {
                        // First drain_inflight enter returns Ok(1) while
                        // batch_limit == 0 suppresses CQE visibility so the
                        // retry branch must run and reach wait #3.
                        Ok(1)
                    }
                    _ => {
                        wait_limit.store(usize::MAX, Ordering::Release);
                        // SAFETY: completion-only wait for the already-consumed read 1.
                        unsafe {
                            ring.submitter().enter::<libc::sigset_t>(
                                0,
                                1,
                                io_uring::EnterFlags::GETEVENTS.bits(),
                                None,
                            )
                        }
                    }
                }
            }));
            let (executor, shared) = ring_executor(&file, &pieces);
            let (tx, rx) = mpsc::channel();
            let first = Arc::new(std::sync::atomic::AtomicBool::new(false));
            for offset in [0, ALIGNMENT] {
                let tx = tx.clone();
                let first = first.clone();
                let batch_limit = batch_limit.clone();
                executor
                    .submit(
                        read_job(memory.address() + offset, offset, ALIGNMENT),
                        move |report| {
                            let is_first = !first.swap(true, Ordering::SeqCst);
                            if is_first {
                                batch_limit.store(0, Ordering::Release);
                            }
                            tx.send((is_first, report.outcome)).unwrap();
                            if is_first {
                                panic!("trigger drain_inflight retry");
                            }
                        },
                    )
                    .unwrap();
            }
            drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);
            let a = rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let b = rx.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(a.1, Ok(()));
            assert_eq!(b.1, Err(IoError::Cancelled));
            let err = executor.close(Duration::from_secs(10)).unwrap_err();
            assert_eq!(err, CloseError::WorkerPanic);
            assert!(err.is_memory_safe_to_unmap());
            assert!(
                wait_calls.load(Ordering::SeqCst) >= 3,
                "drain_inflight must retry after Ok(submitted > 0) with zero CQEs"
            );
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
        }
    }

    #[test]
    fn wake_error_closes_admission_and_sets_broken_before_drain_completes() {
        let scratch = ScratchFile::new("wake-error-closes-before-drain");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let payload = vec![0x6b; ALIGNMENT];
        std::fs::write(&scratch.0, &payload).unwrap();
        let memory = Memory::map(2 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        let mut ring = unfixed_ring(&file, &pieces, true);
        ring.completion_batch_size = 0;
        ring.injected_completion = Some((WAKE_UP, -libc::EIO));

        let (in_drain_tx, in_drain_rx) = mpsc::channel();
        let (release_drain_tx, release_drain_rx) = mpsc::channel();
        let mut waits = 0usize;
        ring.wait = Some(Box::new(move |ring, completion_batch_size| {
            waits += 1;
            if waits == 1 {
                // Submit the in-flight data read without reaping its CQE yet.
                return ring.submit();
            }
            if waits == 2 {
                // Block inside drain_inflight until the test verifies that
                // admission is already closed and broken() is already true.
                in_drain_tx.send(()).unwrap();
                release_drain_rx
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
                *completion_batch_size = usize::MAX;
            }
            ring.submit_and_wait(1)
        }));

        let shared = Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            Some(new_eventfd().unwrap()),
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
        let (inflight_tx, inflight_rx) = mpsc::channel();
        let (queued_tx, queued_rx) = mpsc::channel();
        // Job 1 occupies the single in-flight slot; Job 2 stays queued.
        executor
            .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                inflight_tx.send(report.outcome).unwrap();
            })
            .unwrap();
        executor
            .submit(
                read_job(memory.address() + ALIGNMENT, ALIGNMENT, ALIGNMENT),
                move |report| {
                    queued_tx.send(report.outcome).unwrap();
                },
            )
            .unwrap();
        drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
        let file_lifetime = spawn_ring(&executor, file, ring);

        // Wait until the worker is blocked inside drain_inflight.
        in_drain_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(executor.broken());
        assert_eq!(
            queued_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Err(IoError::Cancelled)
        );
        assert_eq!(
            executor.submit(read_job(memory.address(), 0, ALIGNMENT), |_| {}),
            Err(SubmitError::Closed)
        );

        // Release the blocked drain: the already-issued read must still report Ok(()).
        release_drain_tx.send(()).unwrap();
        assert_eq!(
            inflight_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            Ok(())
        );
        let mut actual = vec![0u8; ALIGNMENT];
        memory.read_at(0, &mut actual);
        assert_eq!(actual, payload);

        let err = executor.close(Duration::from_secs(10)).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
        assert!(!shared.unretired());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn startup_probe_and_trial_unregister_failure_skips_reprobe_and_rolls_back_ring_first() {
        let scratch = ScratchFile::new("startup-unregister-rollback");
        let file = DiskFile::create(&scratch.0, (4 * ALIGNMENT) as u64).unwrap();
        let memory = Memory::map(4 * ALIGNMENT).unwrap();
        let pieces = Pieces::new(&[
            (memory.address(), 2 * ALIGNMENT),
            (memory.address() + 2 * ALIGNMENT, 2 * ALIGNMENT),
        ])
        .unwrap();

        // 1. Unregister failure with EPERM during a prefix trial must NOT be
        //    misclassified as a mapping-eligibility error or trigger another
        //    registration attempt while FirstPage probes remain.
        {
            let memory3 = Memory::map(6 * ALIGNMENT).unwrap();
            let pieces3 = Pieces::new(&[
                (memory3.address(), 2 * ALIGNMENT),
                (memory3.address() + 2 * ALIGNMENT, 2 * ALIGNMENT),
                (memory3.address() + 4 * ALIGNMENT, 2 * ALIGNMENT),
            ])
            .unwrap();
            let register_calls = std::cell::Cell::new(0usize);
            let unregister_calls = std::cell::Cell::new(0usize);
            let saw_register_after_unregister_err = std::cell::Cell::new(false);
            let unregister_failed = std::cell::Cell::new(false);
            let err = Ring::with_buffer_ops(
                &file,
                &pieces3,
                2,
                ALIGNMENT,
                |_, iovecs| {
                    register_calls.set(register_calls.get() + 1);
                    if unregister_failed.get() {
                        saw_register_after_unregister_err.set(true);
                    }
                    // Bulk register (3 full pieces) fails with ENOMEM; first-page
                    // probes (len == ALIGNMENT) succeed; prefix trial (mid = 1 < hi = 2,
                    // full piece of 2 * ALIGNMENT) succeeds and triggers unregister.
                    if iovecs.len() == 3 {
                        return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                    }
                    Ok(())
                },
                |_| {
                    let count = unregister_calls.get() + 1;
                    unregister_calls.set(count);
                    // First 3 unregisters are the first-page probes; 4th is the
                    // prefix trial unregister, which fails with EPERM.
                    if count == 4 {
                        unregister_failed.set(true);
                        return Err(io::Error::from_raw_os_error(libc::EPERM));
                    }
                    Ok(())
                },
            )
            .err()
            .expect("unregister failure must abort startup");
            assert_eq!(err.raw_os_error(), Some(libc::EPERM));
            assert!(unregister_failed.get());
            assert!(
                !saw_register_after_unregister_err.get(),
                "must not call register again after a trial unregister error (register_calls={})",
                register_calls.get()
            );
        }

        // 2. Standalone bounce probe unregister failure returns the error
        //    directly while StartupRing closes the ring before dropping bounce_pool.
        {
            let unregister_calls = std::cell::Cell::new(0usize);
            let unregister_failed = std::cell::Cell::new(false);
            let saw_register_after_unregister_err = std::cell::Cell::new(false);
            let piece0_addr = memory.address();
            let err = Ring::with_buffer_ops(
                &file,
                &pieces,
                2,
                ALIGNMENT,
                |_, iovecs| {
                    if unregister_failed.get() {
                        saw_register_after_unregister_err.set(true);
                    }
                    // Bulk fails with EFAULT; piece 0 fails probe with EFAULT
                    // (NeedsBounce -> allocates bounce_pool), piece 1 passes
                    // first-page probe, then standalone bounce probe registers
                    // bounce_pool and hits unregister EBUSY.
                    if iovecs.len() == 2 {
                        return Err(io::Error::from_raw_os_error(libc::EFAULT));
                    }
                    if iovecs[0].iov_base as usize == piece0_addr {
                        return Err(io::Error::from_raw_os_error(libc::EFAULT));
                    }
                    Ok(())
                },
                |_| {
                    let count = unregister_calls.get() + 1;
                    unregister_calls.set(count);
                    // 1st unregister is piece 1's probe; 2nd is the bounce probe.
                    if count == 2 {
                        unregister_failed.set(true);
                        return Err(io::Error::from_raw_os_error(libc::EBUSY));
                    }
                    Ok(())
                },
            )
            .err()
            .expect("bounce probe unregister failure must abort startup");
            assert_eq!(err.raw_os_error(), Some(libc::EBUSY));
            assert!(unregister_failed.get());
            assert!(!saw_register_after_unregister_err.get());
        }
    }

    #[test]
    fn start_waits_for_ring_activation_falls_back_on_eperm_and_aborts_on_fatal_error() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let config = ExecutorConfig {
            backend: Backend::IoUring,
            queue_depth: 2,
            write_queue_depth: 1,
            max_io_bytes: ALIGNMENT,
            write_bytes_per_second: 1 << 30,
        };

        // 1. EPERM on IORING_REGISTER_ENABLE_RINGS falls back cleanly to an
        //    already-enabled ring and serves real I/O before start returns.
        {
            let scratch = ScratchFile::new("start-enable-eperm-fallback");
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let mut memory = Memory::map(ALIGNMENT).unwrap();
            let payload = vec![0xa7; ALIGNMENT];
            memory.write_at(0, &payload);
            FORCE_ENABLE_ERROR.with(|slot| *slot.borrow_mut() = Some(libc::EPERM));
            let executor = Executor::start(file, &[(memory.address(), memory.size())], config)
                .expect("EPERM enable failure must fall back to an enabled ring");
            assert!(
                FORCE_ENABLE_ERROR.with(|slot| slot.borrow().is_none()),
                "first ring must consume the injected EPERM activation error"
            );
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: 0,
                            address: memory.address(),
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
            assert_eq!(std::fs::read(&scratch.0).unwrap(), payload);
            assert_eq!(executor.close(Duration::from_secs(10)), Ok(()));
        }

        // 2. Fatal non-fallback error (EIO) on ring activation fails
        //    Executor::start synchronously and rolls back already-started threads.
        {
            let scratch = ScratchFile::new("start-enable-fatal-error");
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let memory = Memory::map(ALIGNMENT).unwrap();
            FORCE_ENABLE_ERROR.with(|slot| *slot.borrow_mut() = Some(libc::EIO));
            let err = Executor::start(file, &[(memory.address(), memory.size())], config)
                .err()
                .expect("fatal enable failure must fail Executor::start");
            match err {
                crate::StartError::Ring(io_err) => {
                    assert_eq!(io_err.raw_os_error(), Some(libc::EIO))
                }
                other => panic!("expected StartError::Ring(EIO), got {other:?}"),
            }
        }
    }

    #[test]
    fn producer_wake_failure_closes_admission_and_wakes_idle_worker_for_submit_and_close() {
        let timeout = Duration::from_secs(5);

        // 1. Idle armed worker: submit hits wake failure -> immediately marks
        //    broken & rejects subsequent submits with Closed, and the worker
        //    observes the fault on its bounded wait to cancel the accepted job.
        {
            let scratch = ScratchFile::new("producer-wake-fail-submit");
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let memory = Memory::map(ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let ring = unfixed_ring(&file, &pieces, false);
            let (executor, shared) = ring_executor(&file, &pieces);
            let file_lifetime = spawn_ring(&executor, file, ring);

            // Run one probe read so the worker is running and then enters its
            // idle bounded wait with PollAdd armed.
            let (probe_tx, probe_rx) = mpsc::channel();
            executor
                .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                    probe_tx.send(report.outcome).unwrap();
                })
                .unwrap();
            assert_eq!(probe_rx.recv_timeout(timeout).unwrap(), Ok(()));
            thread::sleep(Duration::from_millis(20));

            shared.set_fail_wake_errno(libc::EIO);
            let (job1_tx, job1_rx) = mpsc::channel();
            let _ = executor
                .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                    job1_tx.send(report.outcome).unwrap();
                })
                .unwrap();
            assert!(executor.broken());
            assert_eq!(
                executor.submit(read_job(memory.address(), 0, ALIGNMENT), |_| {}),
                Err(SubmitError::Closed)
            );
            assert_eq!(
                job1_rx.recv_timeout(timeout).unwrap(),
                Err(IoError::Cancelled)
            );
            let err = executor.close(timeout).unwrap_err();
            assert_eq!(err, CloseError::BackendBreakdown);
            assert!(err.is_memory_safe_to_unmap());
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
        }

        // 2. Idle armed worker: close hits wake failure -> bounded wait lets
        //    the worker exit promptly instead of stalling close until timeout.
        {
            let scratch = ScratchFile::new("producer-wake-fail-close");
            let file = DiskFile::create(&scratch.0, ALIGNMENT as u64).unwrap();
            let memory = Memory::map(ALIGNMENT).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let ring = unfixed_ring(&file, &pieces, false);
            let (executor, shared) = ring_executor(&file, &pieces);
            let file_lifetime = spawn_ring(&executor, file, ring);

            let (probe_tx, probe_rx) = mpsc::channel();
            executor
                .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                    probe_tx.send(report.outcome).unwrap();
                })
                .unwrap();
            assert_eq!(probe_rx.recv_timeout(timeout).unwrap(), Ok(()));
            thread::sleep(Duration::from_millis(20));

            shared.set_fail_wake_errno(libc::EIO);
            let started = Instant::now();
            let err = executor.close(timeout).unwrap_err();
            assert!(started.elapsed() < Duration::from_secs(2));
            assert_eq!(err, CloseError::BackendBreakdown);
            assert!(err.is_memory_safe_to_unmap());
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
        }
    }

    #[test]
    fn partial_submit_breakdown_cancels_unconsumed_write_without_touching_disk() {
        let timeout = Duration::from_secs(10);

        // 1. Callback panic after partial submit: PollAdd + read 0 + read 1 are
        //    consumed by the kernel while a staged WRITE SQE remains unconsumed
        //    in the SQ ring. Draining read 1 and retiring PollAdd via real
        //    completion-only waits must NEVER submit the unconsumed write.
        {
            let scratch = ScratchFile::new("partial-submit-panic-unconsumed-write");
            let file = DiskFile::create(&scratch.0, (3 * ALIGNMENT) as u64).unwrap();
            std::fs::write(&scratch.0, vec![0u8; 3 * ALIGNMENT]).unwrap();
            let mut memory = Memory::map(3 * ALIGNMENT).unwrap();
            memory.write_at(2 * ALIGNMENT, &vec![0xdd; ALIGNMENT]);
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring = Ring::with_buffer_registration(&file, &pieces, 3, ALIGNMENT, |_, _| {
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            })
            .unwrap();
            ring.completion_batch_size = 1;
            ring.wait_once = true;
            ring.wait = Some(Box::new(move |ring, _| {
                // Consume PollAdd + read 0 + read 1 (3 SQEs), leaving write 2
                // unconsumed in the SQ ring. After this single hook runs,
                // wait_once clears `ring.wait` so drain_inflight and
                // retire_wake_poll use production wait_for_completions(to_submit=0).
                // SAFETY: 4 SQEs (PollAdd + 2 reads + 1 write) were staged.
                unsafe {
                    ring.submitter()
                        .enter::<()>(3, 1, io_uring::EnterFlags::GETEVENTS.bits(), None)
                }
            }));
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: 3,
                    write_depth: 1,
                },
                Some(new_eventfd().unwrap()),
            ));
            let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
            let (read_done_tx, read_done_rx) = mpsc::channel();
            let (write_done_tx, write_done_rx) = mpsc::channel();
            let panicked = Arc::new(std::sync::atomic::AtomicBool::new(false));
            for idx in 0..2 {
                let tx = read_done_tx.clone();
                let panicked = panicked.clone();
                executor
                    .submit(
                        read_job(
                            memory.address() + idx * ALIGNMENT,
                            idx * ALIGNMENT,
                            ALIGNMENT,
                        ),
                        move |report| {
                            let should_panic = !panicked.swap(true, Ordering::SeqCst);
                            tx.send((should_panic, report.outcome)).unwrap();
                            if should_panic {
                                panic!("callback panic after partial submit");
                            }
                        },
                    )
                    .unwrap();
            }
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: (2 * ALIGNMENT) as u64,
                            address: memory.address() + 2 * ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| write_done_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            shared.queues.lock().release_write();
            drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);

            let r1 = read_done_rx.recv_timeout(timeout).unwrap();
            let r2 = read_done_rx.recv_timeout(timeout).unwrap();
            assert_eq!(r1.1, Ok(()));
            assert_eq!(r2.1, Err(IoError::Cancelled));
            assert_eq!(
                write_done_rx.recv_timeout(timeout).unwrap(),
                Err(IoError::Cancelled)
            );
            let err = executor.close(timeout).unwrap_err();
            assert_eq!(err, CloseError::WorkerPanic);
            assert!(err.is_memory_safe_to_unmap());
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
            let disk = std::fs::read(&scratch.0).unwrap();
            assert!(
                disk[2 * ALIGNMENT..].iter().all(|&b| b == 0),
                "unconsumed write SQE must never reach disk during panic drain"
            );
        }

        // 2. Wake breakdown after partial submit: PollAdd + read 0 are consumed
        //    while write 1 stays unconsumed in the SQ ring. Draining read 0
        //    must keep read 0's Ok(()) result, cancel write 1, and leave disk
        //    bytes at write 1's offset untouched.
        {
            let scratch = ScratchFile::new("partial-submit-wake-unconsumed-write");
            let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
            std::fs::write(&scratch.0, vec![0u8; 2 * ALIGNMENT]).unwrap();
            let mut memory = Memory::map(2 * ALIGNMENT).unwrap();
            memory.write_at(ALIGNMENT, &vec![0xee; ALIGNMENT]);
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            let mut ring = unfixed_ring(&file, &pieces, false);
            ring.injected_completion = Some((WAKE_UP, -libc::EIO));
            ring.wait_once = true;
            ring.wait = Some(Box::new(move |ring, _| {
                // Consume only PollAdd + read 0 (2 SQEs), leaving write 1 unconsumed.
                // SAFETY: 3 SQEs (PollAdd + 1 read + 1 write) were staged.
                unsafe { ring.submitter().enter::<()>(2, 0, 0, None) }
            }));
            let shared = Arc::new(Shared::new(
                Limits {
                    depth: 2,
                    write_depth: 1,
                },
                Some(new_eventfd().unwrap()),
            ));
            let executor = Executor::new(shared.clone(), pieces, file.size(), ALIGNMENT);
            let (read_tx, read_rx) = mpsc::channel();
            let (write_tx, write_rx) = mpsc::channel();
            executor
                .submit(read_job(memory.address(), 0, ALIGNMENT), move |report| {
                    read_tx.send(report.outcome).unwrap();
                })
                .unwrap();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: ALIGNMENT as u64,
                            address: memory.address() + ALIGNMENT,
                            len: ALIGNMENT,
                        }],
                    },
                    move |report| write_tx.send(report.outcome).unwrap(),
                )
                .unwrap();
            shared.queues.lock().release_write();
            drain_eventfd(shared.eventfd.as_ref().unwrap().as_raw_fd()).unwrap();
            let file_lifetime = spawn_ring(&executor, file, ring);

            assert_eq!(read_rx.recv_timeout(timeout).unwrap(), Ok(()));
            assert_eq!(
                write_rx.recv_timeout(timeout).unwrap(),
                Err(IoError::Cancelled)
            );
            let err = executor.close(timeout).unwrap_err();
            assert_eq!(err, CloseError::BackendBreakdown);
            assert!(err.is_memory_safe_to_unmap());
            assert!(!shared.unretired());
            assert!(file_lifetime.upgrade().is_none());
            let disk = std::fs::read(&scratch.0).unwrap();
            assert!(
                disk[ALIGNMENT..].iter().all(|&b| b == 0),
                "unconsumed write SQE must never reach disk during wake breakdown drain"
            );
        }
    }
}
