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
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use io_uring::{opcode, squeue, types, IoUring};

use crate::{
    bounce::{CopyDone, CopyPool, CopyTask},
    dispatch::{self, Chunk, Finished, Queues, RingWork, Shared},
    executor::{Direction, IoError, Pieces, RegistrationMode, PIECE_BYTES},
    file::{short_io, DiskFile, ALIGNMENT},
    memory::{hugetlb_range_kinds, is_range_accessible, BounceMemory, HugeTlbKind},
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShortReadProbe {
    Short {
        expected: usize,
        done: usize,
        eof: bool,
    },
    Os(i32),
}

impl ShortReadProbe {
    fn from_result(result: Result<(), IoError>) -> Self {
        match result {
            Err(IoError::Short {
                expected,
                done,
                eof,
            }) => Self::Short {
                expected,
                done,
                eof,
            },
            Err(IoError::Os(errno)) => Self::Os(errno),
            Ok(()) | Err(IoError::Cancelled) => {
                unreachable!("probe_short_io returns IoError::Short or IoError::Os")
            }
        }
    }

    fn into_error(self) -> IoError {
        match self {
            Self::Short {
                expected,
                done,
                eof,
            } => IoError::Short {
                expected,
                done,
                eof,
            },
            Self::Os(errno) => IoError::Os(errno),
        }
    }

    fn takes_precedence_over_copy_fault(self) -> bool {
        matches!(self, Self::Short { eof: true, .. } | Self::Os(_))
    }
}

/// One in-flight request in a ring slot, tracking progress across short I/Os
/// and bounce-prepared write slices.
#[derive(Clone, Copy)]
struct InFlight {
    chunk: Chunk,
    done: usize,
    /// Bytes counted in `Queues::inflight_bytes` for a direct / read / inline
    /// `RingWork::Issue` item (`chunk.len - initial_done`).
    accounted_bytes: usize,
    /// Starting `done` offset copied to byte 0 of this slot's bounce buffer.
    bounce_base: usize,
    /// Unissued bytes of a `CopyPool`-prepared bounce write still counted in
    /// `Queues::preparing_write_bytes`.
    prepared_rem: usize,
    /// Admitted kernel SQE slice length for a `CopyPool`-prepared bounce
    /// write (`0` for reads and direct or inline-bounced writes).
    issued_len: usize,
    /// Active read-contention epoch in which this write SQE spent `16:1` read
    /// credit (`None` for reads and uncontended writes).
    credit_epoch: Option<u64>,
    /// Short-read EOF / `fstat` probe result captured at CQE reap before an
    /// asynchronous `CopyPool` bounce copy delivers valid prefix bytes.
    short_read_probe: Option<ShortReadProbe>,
    retries: u8,
    ioprio: u16,
    retried_without_ioprio: bool,
    route: PieceRoute,
    sq_sequence: u64,
}

impl InFlight {
    fn direct(chunk: Chunk, route: PieceRoute) -> Self {
        Self::issued(chunk, 0, route, 0, None)
    }

    fn issued(
        chunk: Chunk,
        done: usize,
        route: PieceRoute,
        retries: u8,
        credit_epoch: Option<u64>,
    ) -> Self {
        Self {
            chunk,
            done,
            accounted_bytes: chunk.len - done,
            bounce_base: 0,
            prepared_rem: 0,
            issued_len: 0,
            credit_epoch,
            short_read_probe: None,
            retries,
            ioprio: 0,
            retried_without_ioprio: false,
            route,
            sq_sequence: 0,
        }
    }

    fn preparing_write(chunk: Chunk, done: usize, route: PieceRoute, retries: u8) -> Self {
        Self {
            chunk,
            done,
            accounted_bytes: 0,
            bounce_base: done,
            prepared_rem: chunk.len - done,
            issued_len: 0,
            credit_epoch: None,
            short_read_probe: None,
            retries,
            ioprio: 0,
            retried_without_ioprio: false,
            route,
            sq_sequence: 0,
        }
    }

    fn set_ioprio(&mut self, use_ioprio: &AtomicBool) {
        self.ioprio = if !self.retried_without_ioprio && use_ioprio.load(Ordering::Relaxed) {
            match self.chunk.direction {
                Direction::Read => IOPRIO_READ,
                Direction::Write => IOPRIO_WRITE,
            }
        } else {
            0
        };
    }

    fn retry_without_ioprio(&mut self, result: i32) -> bool {
        if self.ioprio != 0 && matches!(-result, libc::EINVAL | libc::EOPNOTSUPP) {
            self.ioprio = 0;
            self.retried_without_ioprio = true;
            true
        } else {
            false
        }
    }

    fn finish_ioprio_probe(&mut self, result: i32, use_ioprio: &AtomicBool) {
        if self.retried_without_ioprio {
            self.retried_without_ioprio = false;
            if !matches!(-result, libc::EINVAL | libc::EOPNOTSUPP) {
                use_ioprio.store(false, Ordering::Relaxed);
            }
        }
    }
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
    bounce_pool: Option<Arc<BounceMemory>>,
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
            None,
            depth,
            max_io_bytes,
            &mut bounce_pool,
            register,
            unregister,
        )
    }

    #[cfg(test)]
    fn register_with_skip_fixed(
        buffers: &[libc::iovec],
        skip_fixed_pieces: &[bool],
        depth: usize,
        max_io_bytes: usize,
        register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut bounce_pool = None;
        Self::register_with_pool_and_skip_fixed(
            buffers,
            skip_fixed_pieces,
            depth,
            max_io_bytes,
            &mut bounce_pool,
            register,
            unregister,
        )
    }

    fn register_with_pool(
        buffers: &[libc::iovec],
        known_skip_fixed: Option<&[bool]>,
        depth: usize,
        max_io_bytes: usize,
        bounce_pool: &mut Option<Arc<BounceMemory>>,
        register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        let discovered;
        let skip_fixed_pieces = match known_skip_fixed {
            Some(flags) => flags,
            None => {
                let ranges: Vec<(usize, usize)> = buffers
                    .iter()
                    .map(|iov| (iov.iov_base as usize, iov.iov_len))
                    .collect();
                discovered = hugetlb_range_kinds(&ranges)
                    .into_iter()
                    .map(HugeTlbKind::skip_fixed_registration)
                    .collect::<Vec<_>>();
                &discovered
            }
        };
        Self::register_with_pool_and_skip_fixed(
            buffers,
            skip_fixed_pieces,
            depth,
            max_io_bytes,
            bounce_pool,
            register,
            unregister,
        )
    }

    fn register_with_pool_and_skip_fixed(
        buffers: &[libc::iovec],
        skip_fixed_pieces: &[bool],
        depth: usize,
        max_io_bytes: usize,
        bounce_pool: &mut Option<Arc<BounceMemory>>,
        register: impl FnMut(&[libc::iovec]) -> io::Result<()>,
        unregister: impl FnMut() -> io::Result<()>,
    ) -> io::Result<Self> {
        assert_eq!(skip_fixed_pieces.len(), buffers.len());
        let skipped_fixed = skip_fixed_pieces.iter().filter(|&&skip| skip).count();
        if skipped_fixed == 0 {
            return Self::register_eligible(
                buffers,
                0,
                depth,
                max_io_bytes,
                bounce_pool,
                register,
                unregister,
            );
        }
        if skipped_fixed == buffers.len() {
            tracing::info!(
                fixed = 0,
                direct_unfixed = buffers.len(),
                bounce_fixed = 0,
                bounce_unfixed = 0,
                skipped_fixed,
                "io_uring buffer routes"
            );
            return Ok(Self {
                piece_routes: vec![PieceRoute::DirectUnfixed; buffers.len()],
                bounce_pool: None,
                bounce_route: PieceRoute::BounceUnfixed,
                registered_fixed: false,
            });
        }

        let mut eligible_indices = Vec::with_capacity(buffers.len() - skipped_fixed);
        let mut eligible_buffers = Vec::with_capacity(buffers.len() - skipped_fixed);
        for (index, (&buffer, &skip)) in buffers.iter().zip(skip_fixed_pieces).enumerate() {
            if !skip {
                eligible_indices.push(index);
                eligible_buffers.push(buffer);
            }
        }
        let eligible = Self::register_eligible(
            &eligible_buffers,
            skipped_fixed,
            depth,
            max_io_bytes,
            bounce_pool,
            register,
            unregister,
        )?;
        let mut piece_routes = vec![PieceRoute::DirectUnfixed; buffers.len()];
        for (index, route) in eligible_indices.into_iter().zip(eligible.piece_routes) {
            piece_routes[index] = route;
        }
        Ok(Self {
            piece_routes,
            bounce_pool: eligible.bounce_pool,
            bounce_route: eligible.bounce_route,
            registered_fixed: eligible.registered_fixed,
        })
    }

    fn register_eligible(
        buffers: &[libc::iovec],
        skipped_fixed: usize,
        depth: usize,
        max_io_bytes: usize,
        bounce_pool: &mut Option<Arc<BounceMemory>>,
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
                    direct_unfixed = skipped_fixed,
                    bounce_fixed = 0,
                    bounce_unfixed = 0,
                    skipped_fixed,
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
                    skipped_fixed,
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

    #[allow(clippy::too_many_arguments)]
    fn register_per_piece(
        buffers: &[libc::iovec],
        skipped_fixed: usize,
        depth: usize,
        max_io_bytes: usize,
        error: io::Error,
        bounce_pool: &mut Option<Arc<BounceMemory>>,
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
            direct_unfixed = buffers.len() - fixed_count - bounce_count + skipped_fixed,
            bounce_fixed = if bounce_fixed { bounce_count } else { 0 },
            bounce_unfixed = if bounce_fixed { 0 } else { bounce_count },
            skipped_fixed,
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

fn map_bounce_pool(depth: usize, max_io_bytes: usize) -> io::Result<Arc<BounceMemory>> {
    let bytes = depth
        .checked_mul(max_io_bytes)
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    BounceMemory::map(bytes).map(Arc::new)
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
    // Drop `copies` (joining worker threads) and `ring` before `buffers`'s
    // registered bounce pool.
    copies: Option<CopyPool>,
    ring: Option<IoUring>,
    fd: RawFd,
    depth: usize,
    max_io_bytes: usize,
    bounce_workers: usize,
    use_ioprio: AtomicBool,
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
    copy_completions: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    ring_fd_registered: std::sync::Arc<AtomicBool>,
    #[cfg(test)]
    request_range: Option<Box<TestRequestRange>>,
    #[cfg(test)]
    on_completion: Option<Box<TestCompletion>>,
    #[cfg(test)]
    map_completion: Option<Box<TestMapCompletion>>,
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
type TestMapCompletion = dyn FnMut(InFlight, i32) -> i32 + Send;

#[cfg(test)]
type TestWait = dyn FnMut(&IoUring, &mut usize) -> io::Result<usize> + Send;

#[cfg(test)]
type TestUnregister = dyn FnMut(&IoUring) -> io::Result<()> + Send;

#[cfg(test)]
type TestShortIoProbe = dyn FnMut(Chunk, usize) -> Result<(), IoError> + Send;

struct RingTeardown<'a> {
    io_ring: Option<IoUring>,
    ring: Option<Ring>,
    requests: Requests,
    shared: &'a Arc<Shared>,
    completed: bool,
}

enum ActiveRing<'a> {
    Split {
        submitter: io_uring::Submitter<'a>,
        sq: io_uring::squeue::SubmissionQueue<'a>,
        cq: io_uring::cqueue::CompletionQueue<'a>,
        ring_fd_registered: bool,
    },
    #[cfg(test)]
    Raw(&'a mut IoUring),
}

impl<'a> ActiveRing<'a> {
    fn new(io_ring: &'a mut IoUring, #[cfg(test)] use_raw: bool) -> Self {
        #[cfg(test)]
        if use_raw {
            return Self::Raw(io_ring);
        }
        let (mut submitter, sq, cq) = io_ring.split();
        let ring_fd_registered = match retry_eintr(|| submitter.register_ring_fd()) {
            Ok(()) => true,
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP)
                ) =>
            {
                false
            }
            Err(error) => {
                tracing::debug!(%error, "io_uring register_ring_fd unavailable; using raw ring fd");
                false
            }
        };
        Self::Split {
            submitter,
            sq,
            cq,
            ring_fd_registered,
        }
    }

    #[cfg(test)]
    fn ring_fd_registered(&self) -> bool {
        matches!(
            self,
            Self::Split {
                ring_fd_registered: true,
                ..
            }
        )
    }

    fn sq_space(&mut self, wake_poll_armed: bool) -> usize {
        let avail = match self {
            Self::Split { sq, .. } => {
                sq.sync();
                sq.capacity().saturating_sub(sq.len())
            }
            #[cfg(test)]
            Self::Raw(ring) => {
                let submission = ring.submission();
                submission.capacity().saturating_sub(submission.len())
            }
        };
        if wake_poll_armed {
            avail
        } else {
            avail.saturating_sub(1)
        }
    }

    fn with_submission(&mut self, f: impl FnOnce(&mut io_uring::squeue::SubmissionQueue<'_>)) {
        match self {
            Self::Split { sq, .. } => {
                f(sq);
                sq.sync();
            }
            #[cfg(test)]
            Self::Raw(ring) => {
                let mut submission = ring.submission();
                f(&mut submission);
            }
        }
    }

    fn submit_and_wait(
        &mut self,
        #[cfg(test)] wait: &mut Option<Box<TestWait>>,
        #[cfg(test)] batch_size: &mut usize,
    ) -> io::Result<usize> {
        match self {
            Self::Split {
                submitter, sq, cq, ..
            } => {
                cq.sync();
                // Skip the kernel doorbell when no new SQEs are queued and CQEs are ready.
                if sq.is_empty() && !io_uring::cqueue::CompletionQueue::is_empty(cq) {
                    return Ok(0);
                }
                submitter.submit_and_wait(1)
            }
            #[cfg(test)]
            Self::Raw(ring) => {
                if let Some(wait) = wait {
                    return wait(ring, batch_size);
                }
                if ring.submission().is_empty()
                    && !io_uring::cqueue::CompletionQueue::is_empty(&ring.completion())
                {
                    return Ok(0);
                }
                ring.submit_and_wait(1)
            }
        }
    }

    fn refresh_sq_head(&mut self, sq_tail: u64, sq_head: &mut u64) -> bool {
        match self {
            Self::Split { sq, .. } => {
                sq.sync();
                *sq_head = sq_tail - sq.len() as u64;
                !sq.is_empty()
            }
            #[cfg(test)]
            Self::Raw(ring) => {
                let submission = ring.submission();
                *sq_head = sq_tail - submission.len() as u64;
                !submission.is_empty()
            }
        }
    }

    fn reap_completions(&mut self, #[cfg(test)] batch_size: usize) -> Vec<(u64, i32)> {
        match self {
            Self::Split { cq, .. } => {
                cq.sync();
                #[cfg(test)]
                let completions: Vec<_> = cq
                    .by_ref()
                    .take(batch_size)
                    .map(|c| (c.user_data(), c.result()))
                    .collect();
                #[cfg(not(test))]
                let completions: Vec<_> =
                    cq.by_ref().map(|c| (c.user_data(), c.result())).collect();
                cq.sync();
                completions
            }
            #[cfg(test)]
            Self::Raw(ring) => ring
                .completion()
                .take(batch_size)
                .map(|c| (c.user_data(), c.result()))
                .collect(),
        }
    }
}

impl Drop for ActiveRing<'_> {
    fn drop(&mut self) {
        if let Self::Split {
            submitter,
            ring_fd_registered: true,
            ..
        } = self
        {
            let _ = retry_eintr(|| submitter.unregister_ring_fd());
        }
    }
}

struct SliceOutcome {
    chunk: Chunk,
    done: usize,
    issued_len: usize,
    failed_len: usize,
    prior_prepared_rem: usize,
    outcome: Result<(), IoError>,
}

struct Requests {
    free: Vec<usize>,
    slots: Vec<Option<InFlight>>,
    copy_slots: Vec<Option<InFlight>>,
    kernel_inflight: usize,
    copy_inflight: usize,
    retries: VecDeque<InFlight>,
    ready: VecDeque<(usize, InFlight)>,
    admitted_ready: VecDeque<(usize, InFlight)>,
    to_prepare: VecDeque<InFlight>,
    to_issue: VecDeque<InFlight>,
    outcomes: Vec<(Chunk, usize, usize, Result<(), IoError>)>,
    prepared_outcomes: Vec<(Chunk, usize, Result<(), IoError>)>,
    slice_outcomes: Vec<SliceOutcome>,
    write_requeues: Vec<(Chunk, usize, usize, u8, Option<u64>)>,
    untagged_write_retries: Vec<(u64, u64)>,
}

impl Requests {
    fn record_untagged_write_retry(&mut self, inflight: InFlight) {
        if inflight.retried_without_ioprio {
            let offset = inflight.chunk.file_offset + inflight.done as u64;
            self.untagged_write_retries
                .push((inflight.chunk.job, offset));
        }
    }

    fn take_untagged_write_retry(&mut self, job: u64, offset: u64) -> bool {
        let Some(pos) = self
            .untagged_write_retries
            .iter()
            .position(|&entry| entry == (job, offset))
        else {
            return false;
        };
        self.untagged_write_retries.swap_remove(pos);
        true
    }

    fn requeue_retry(
        &mut self,
        inflight: InFlight,
        issued_bytes: usize,
        credit_epoch: Option<u64>,
    ) {
        if inflight.chunk.direction == Direction::Write {
            self.record_untagged_write_retry(inflight);
            self.write_requeues.push((
                inflight.chunk,
                issued_bytes,
                inflight.done,
                inflight.retries,
                credit_epoch,
            ));
        } else {
            self.retries.push_back(inflight);
        }
    }

    fn has_pending_outcomes(&self) -> bool {
        !self.outcomes.is_empty()
            || !self.prepared_outcomes.is_empty()
            || !self.slice_outcomes.is_empty()
            || !self.write_requeues.is_empty()
    }

    fn push_outcome(&mut self, inflight: InFlight, outcome: Result<(), IoError>) {
        self.outcomes.push((
            inflight.chunk,
            inflight.accounted_bytes,
            inflight.done,
            outcome,
        ));
    }

    fn drain_outcomes(&mut self, queues: &mut Queues, finished: &mut Finished) {
        for (chunk, accounted_bytes, done, outcome) in self.outcomes.drain(..) {
            queues.finish_accounted(chunk, accounted_bytes, done, outcome, finished);
        }
        for (chunk, prepared_rem, outcome) in self.prepared_outcomes.drain(..) {
            queues.retire_prepared_write(chunk, prepared_rem, outcome, finished);
        }
        for slice in self.slice_outcomes.drain(..) {
            queues.finish_write_slice_final(
                slice.chunk,
                slice.done,
                slice.issued_len,
                slice.failed_len,
                slice.outcome,
                slice.prior_prepared_rem,
                finished,
            );
        }
    }

    fn take_finished(&mut self, queues: &mut Queues) -> Finished {
        let mut finished = Vec::new();
        self.drain_outcomes(queues, &mut finished);
        for (chunk, issued_bytes, done, retries, credit_epoch) in self.write_requeues.drain(..) {
            queues.requeue_write(
                chunk,
                issued_bytes,
                done,
                retries,
                credit_epoch,
                &mut finished,
            );
        }
        finished
    }

    fn break_down(&mut self, shared: &Shared, sq_head: u64) -> Finished {
        let mut queues = shared.queues.lock();
        let mut finished = Vec::new();
        self.drain_outcomes(&mut queues, &mut finished);
        finished.extend(queues.break_down());
        // These chunks have no kernel SQE referencing their memory (CopyPool
        // has already joined); retire each according to its queue accounting.
        for inflight in self
            .copy_slots
            .iter_mut()
            .filter_map(Option::take)
            .chain(self.ready.drain(..).map(|(_, io)| io))
            .chain(self.to_prepare.drain(..))
            .chain(self.admitted_ready.drain(..).map(|(_, io)| io))
            .chain(self.retries.drain(..))
            .chain(self.to_issue.drain(..))
        {
            cancel_inflight(inflight, &mut queues, &mut finished);
        }
        for (chunk, issued_bytes, done, ..) in self.write_requeues.drain(..) {
            queues.finish_accounted(
                chunk,
                issued_bytes,
                done,
                Err(IoError::Cancelled),
                &mut finished,
            );
        }
        self.untagged_write_retries.clear();
        self.copy_inflight = 0;
        retire_slots(&mut self.slots, sq_head, &mut queues, &mut finished);
        self.kernel_inflight = self.slots.iter().filter(|slot| slot.is_some()).count();
        drop(queues);
        shared.wake();
        finished
    }
}

fn cancel_inflight(io: InFlight, queues: &mut Queues, finished: &mut Finished) {
    if io.issued_len > 0 {
        queues.finish_write_slice_final(
            io.chunk,
            io.done,
            io.issued_len,
            io.issued_len,
            Err(IoError::Cancelled),
            io.prepared_rem,
            finished,
        );
    } else if io.prepared_rem > 0 {
        queues.retire_prepared_write(io.chunk, io.prepared_rem, Err(IoError::Cancelled), finished);
    } else {
        queues.finish_accounted(
            io.chunk,
            io.accounted_bytes,
            io.done,
            Err(IoError::Cancelled),
            finished,
        );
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
                cancel_inflight(io, queues, finished);
            }
        }
    }
}

impl Drop for RingTeardown<'_> {
    fn drop(&mut self) {
        let Some(mut ring) = self.ring.take() else {
            return;
        };
        if let Some(io_ring) = self.io_ring.take() {
            ring.ring = Some(io_ring);
        }
        if !self.completed {
            // Stop new job admission and mark the backend broken before
            // joining CopyPool workers, while keeping active-copy retirement
            // and completion callbacks behind the join so buffer owners stay
            // held until every copy worker exits.
            self.shared.queues.lock().mark_broken();
            self.shared.work.notify_all();
        }
        // Join bounce copy workers first so no user-space thread touches caller
        // memory or BounceMemory while teardown inspects kernel SQE retirement.
        drop(ring.copies.take());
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
        drop(self.copies.take());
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
    #[cfg(test)]
    pub(crate) fn new(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
    ) -> io::Result<Self> {
        Self::new_with_workers(file, pieces, depth, max_io_bytes, 4)
    }

    pub(crate) fn new_with_workers(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        bounce_workers: usize,
    ) -> io::Result<Self> {
        Self::with_buffer_ops(
            file,
            pieces,
            depth,
            max_io_bytes,
            bounce_workers,
            |ring, iovecs| {
                // SAFETY: the caller keeps its pieces mapped until close succeeds.
                // The ring owns the bounce pool and drops it after tearing down
                // the ring. If data SQEs are still outstanding it keeps both.
                unsafe { ring.submitter().register_buffers(iovecs) }
            },
            |ring| ring.submitter().unregister_buffers(),
        )
    }

    pub(crate) fn registration_mode(&self) -> RegistrationMode {
        if !self.buffers.piece_routes.is_empty()
            && self
                .buffers
                .piece_routes
                .iter()
                .all(|route| matches!(route, PieceRoute::Fixed(_)))
        {
            RegistrationMode::Fixed
        } else if self.buffers.bounce_pool.is_some()
            && matches!(self.buffers.bounce_route, PieceRoute::BounceFixed(_))
        {
            RegistrationMode::BounceFixed
        } else if self.buffers.registered_fixed {
            RegistrationMode::Fixed
        } else {
            RegistrationMode::Unregistered
        }
    }

    #[cfg(test)]
    fn with_buffer_registration(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::with_buffer_ops(file, pieces, depth, max_io_bytes, 4, register, |ring| {
            ring.submitter().unregister_buffers()
        })
    }

    fn with_buffer_ops(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        bounce_workers: usize,
        mut register: impl FnMut(&IoUring, &[libc::iovec]) -> io::Result<()>,
        mut unregister: impl FnMut(&IoUring) -> io::Result<()>,
    ) -> io::Result<Self> {
        struct StartupRing {
            ring: Option<IoUring>,
            bounce_pool: Option<Arc<BounceMemory>>,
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
            pieces.skip_fixed_flags(),
            depth,
            max_io_bytes,
            &mut startup.bounce_pool,
            |iovecs| register(ring_ref, iovecs),
            || unregister(ring_ref),
        )?;
        Ok(Self {
            copies: None,
            ring: startup.ring.take(),
            fd: file.raw_fd(),
            depth,
            max_io_bytes,
            bounce_workers,
            use_ioprio: AtomicBool::new(true),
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
            copy_completions: Default::default(),
            #[cfg(test)]
            ring_fd_registered: Default::default(),
            #[cfg(test)]
            request_range: None,
            #[cfg(test)]
            on_completion: None,
            #[cfg(test)]
            map_completion: None,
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

    pub(crate) fn run(mut self, shared: &Arc<Shared>) {
        let depth = self.depth;
        let io_ring = self.ring.take();
        let callback_panic = {
            let mut teardown = RingTeardown {
                io_ring,
                ring: Some(self),
                requests: Requests {
                    free: (0..depth).rev().collect(),
                    slots: vec![None; depth],
                    copy_slots: vec![None; depth],
                    kernel_inflight: 0,
                    copy_inflight: 0,
                    retries: VecDeque::with_capacity(depth),
                    ready: VecDeque::with_capacity(depth),
                    admitted_ready: VecDeque::with_capacity(depth),
                    to_prepare: VecDeque::with_capacity(depth),
                    to_issue: VecDeque::with_capacity(depth),
                    outcomes: Vec::with_capacity(depth),
                    prepared_outcomes: Vec::with_capacity(depth),
                    slice_outcomes: Vec::with_capacity(depth),
                    write_requeues: Vec::with_capacity(depth),
                    untagged_write_retries: Vec::new(),
                },
                shared,
                completed: false,
            };
            let io_ring = teardown.io_ring.as_mut().expect("the worker owns its ring");
            let ring = teardown.ring.as_mut().expect("the worker owns its ring");
            match ring.run_worker(io_ring, shared, &mut teardown.requests) {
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

    pub(crate) fn ensure_copy_pool(&mut self, shared: &Arc<Shared>) -> io::Result<()> {
        if self.copies.is_some() || self.bounce_workers == 0 {
            return Ok(());
        }
        let Some(pool) = self.buffers.bounce_pool.as_ref() else {
            return Ok(());
        };
        let copies = CopyPool::start(
            pool.clone(),
            shared.clone(),
            self.bounce_workers,
            self.depth,
            #[cfg(test)]
            self.bounce_copies.clone(),
            #[cfg(test)]
            self.copy_completions.clone(),
        )?;
        self.copies = Some(copies);
        Ok(())
    }

    fn demote_to_bounce(&mut self, piece: u16, shared: &Arc<Shared>) -> io::Result<()> {
        if !self.buffers.piece_routes[usize::from(piece)].bounced()
            && self.buffers.bounce_pool.is_none()
        {
            self.buffers.bounce_pool = Some(map_bounce_pool(self.depth, self.max_io_bytes)?);
        }
        self.ensure_copy_pool(shared)?;
        self.buffers
            .demote_to_bounce(piece, self.depth, self.max_io_bytes)
    }

    fn handle_copy_done(&self, done: CopyDone, requests: &mut Requests) {
        let mut inflight = requests.copy_slots[done.slot]
            .take()
            .expect("completion of an active bounce copy");
        requests.copy_inflight -= 1;
        match inflight.chunk.direction {
            Direction::Write => match done.outcome {
                Ok(()) => requests.ready.push_back((done.slot, inflight)),
                Err(errno) => {
                    requests.free.push(done.slot);
                    requests.prepared_outcomes.push((
                        inflight.chunk,
                        inflight.prepared_rem,
                        Err(IoError::Os(errno)),
                    ));
                }
            },
            Direction::Read => {
                requests.free.push(done.slot);
                let copy_result = done.outcome.map_err(IoError::Os);
                let outcome = if let Some(short) = inflight.short_read_probe.take() {
                    debug_assert_ne!(done.len, inflight.chunk.len - inflight.done);
                    if short.takes_precedence_over_copy_fault() {
                        Err(short.into_error())
                    } else if let Err(copy_error) = copy_result {
                        Err(copy_error)
                    } else if matches!(short, ShortReadProbe::Short { eof: false, .. })
                        && done.len > 0
                        && done.len % ALIGNMENT == 0
                    {
                        // O_DIRECT can resume after aligned progress when not at EOF.
                        inflight.done += done.len;
                        inflight.retries = 0;
                        requests.retries.push_back(inflight);
                        return;
                    } else {
                        Err(short.into_error())
                    }
                } else {
                    debug_assert_eq!(done.len, inflight.chunk.len - inflight.done);
                    copy_result
                };
                requests.push_outcome(inflight, outcome);
            }
        }
    }

    fn flush_outcomes(
        &self,
        shared: &Shared,
        requests: &mut Requests,
        always_notify: bool,
    ) -> Option<Box<dyn std::any::Any + Send>> {
        let has_pending = requests.has_pending_outcomes();
        let finished = if has_pending {
            let mut queues = shared.queues.lock();
            requests.take_finished(&mut queues)
        } else {
            Vec::new()
        };
        if has_pending || always_notify {
            shared.work.notify_all();
        }
        dispatch::report_catching(finished)
    }

    fn submit_copy_task(
        &self,
        slot: usize,
        direction: Direction,
        caller_address: usize,
        len: usize,
        inflight: InFlight,
        requests: &mut Requests,
    ) -> bool {
        let copies = self.copies.as_ref().expect("active CopyPool");
        if copies
            .submit(CopyTask {
                slot,
                direction,
                offset: slot * self.max_io_bytes,
                caller_address,
                len,
            })
            .is_ok()
        {
            requests.copy_slots[slot] = Some(inflight);
            requests.copy_inflight += 1;
            true
        } else {
            requests.free.push(slot);
            false
        }
    }

    fn handle_prepared_write_cqe(
        &mut self,
        shared: &Shared,
        slot: usize,
        mut inflight: InFlight,
        result: i32,
        prepare_cap: usize,
        requests: &mut Requests,
    ) {
        let issue_len = inflight.issued_len;
        let prior_prepared_rem = inflight.prepared_rem;
        let credit_epoch = inflight.credit_epoch.take();
        let requeue_slice = |inflight: &mut InFlight, unwritten: usize, requests: &mut Requests| {
            let keep_slot = {
                let mut queues = shared.queues.lock();
                if prior_prepared_rem > 0 || queues.can_keep_prepared_slot(prepare_cap) {
                    queues.complete_partial_write_slice(
                        inflight.chunk.job,
                        issue_len,
                        unwritten,
                        prior_prepared_rem,
                        credit_epoch,
                    );
                    true
                } else {
                    false
                }
            };
            if keep_slot {
                inflight.prepared_rem = prior_prepared_rem + unwritten;
                inflight.issued_len = 0;
                requests.ready.push_front((slot, *inflight));
            } else {
                requests.free.push(slot);
                requests.requeue_retry(*inflight, issue_len, credit_epoch);
            }
        };
        let retry_same_slice = if inflight.retry_without_ioprio(result) {
            true
        } else if matches!(-result, libc::EINTR | libc::EAGAIN | libc::EBUSY)
            && inflight.retries < MAX_TRANSIENT_RETRIES
        {
            inflight.retries += 1;
            true
        } else {
            false
        };
        if retry_same_slice {
            requeue_slice(&mut inflight, issue_len, requests);
            return;
        }
        inflight.finish_ioprio_probe(result, &self.use_ioprio);
        let (done, failed_len, outcome) = match usize::try_from(result) {
            Ok(n) if n > issue_len => (inflight.done, issue_len, Err(IoError::Os(libc::EIO))),
            Ok(n) if n == issue_len || (n > 0 && n % ALIGNMENT == 0) => {
                let unwritten = issue_len - n;
                inflight.done += n;
                inflight.retries = 0;
                if prior_prepared_rem + unwritten > 0 {
                    requeue_slice(&mut inflight, unwritten, requests);
                    return;
                }
                (inflight.done, 0, Ok(()))
            }
            Ok(n) => {
                let done = inflight.done + n;
                (
                    done,
                    issue_len - n,
                    self.probe_short_io(inflight.chunk, done),
                )
            }
            Err(_) => (inflight.done, issue_len, Err(IoError::Os(-result))),
        };
        requests.free.push(slot);
        requests.slice_outcomes.push(SliceOutcome {
            chunk: inflight.chunk,
            done,
            issued_len: issue_len,
            failed_len,
            prior_prepared_rem,
            outcome,
        });
    }

    fn retire_wake_poll(
        &mut self,
        shared: &Shared,
        eventfd: RawFd,
        allow_submit: bool,
    ) -> io::Result<()> {
        let mut io_ring = self.ring.take().expect("ring open");
        let res = self.retire_wake_poll_on(&mut io_ring, shared, eventfd, allow_submit);
        self.ring = Some(io_ring);
        res
    }

    fn retire_wake_poll_on(
        &mut self,
        io_ring: &mut IoUring,
        shared: &Shared,
        eventfd: RawFd,
        allow_submit: bool,
    ) -> io::Result<()> {
        let mut signalled = false;
        let mut retries = 0usize;
        while self.wake_poll_armed {
            if self.reap_completions_for_wake(io_ring, eventfd)? {
                return Ok(());
            }
            if !signalled {
                // Signal the level-triggered eventfd so the armed PollAdd fires
                // and retires before IORING_UNREGISTER_BUFFERS (Linux 5.10).
                if let Err(error) = shared.try_wake_force() {
                    if self.reap_completions_for_wake(io_ring, eventfd)? {
                        return Ok(());
                    }
                    return Err(error);
                }
                signalled = true;
            }
            let wait = if allow_submit {
                self.submit_and_wait_on(io_ring)
            } else {
                wait_for_events_without_submit_on(io_ring)
            };
            match wait {
                Ok(_) => {
                    if self.reap_completions_for_wake(io_ring, eventfd)? {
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

    fn reap_completions_for_wake(
        &mut self,
        io_ring: &mut IoUring,
        eventfd: RawFd,
    ) -> io::Result<bool> {
        for (user_data, result) in self.reap_completions_on(io_ring) {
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
        io_ring: &mut IoUring,
        shared: &Arc<Shared>,
        requests: &mut Requests,
    ) -> io::Result<Option<Box<dyn std::any::Any + Send>>> {
        if self.r_disabled {
            retry_eintr(|| io_ring.submitter().register_enable_rings())?;
            self.r_disabled = false;
        }
        self.ensure_copy_pool(shared)?;
        let eventfd = shared
            .eventfd
            .as_ref()
            .expect("the io_uring backend wakes through an eventfd")
            .as_raw_fd();
        let mut active = ActiveRing::new(
            io_ring,
            #[cfg(test)]
            self.wait.is_some(),
        );
        #[cfg(test)]
        self.ring_fd_registered
            .store(active.ring_fd_registered(), Ordering::Release);
        let mut submit_retry = SubmitRetry::default();
        loop {
            // Clear before checking either producer queue (`copies` or `queues`).
            // Any producer publishing after the checks observes `WAKE_IDLE` in
            // the new epoch and signals the eventfd.
            shared.clear_wake_pending();
            while let Some(done) = self.copies.as_ref().and_then(|copies| copies.completed()) {
                self.handle_copy_done(done, requests);
            }
            if let Some(payload) = self.flush_outcomes(shared, requests, false) {
                return Ok(Some(payload));
            }
            let sq_space = active.sq_space(self.wake_poll_armed);
            // Cap async bounce-write slot reservation to half the ring so reads
            // always retain free slots even when `write_queue_depth == queue_depth`.
            let prepare_cap = if self.copies.is_some() {
                self.depth / 2
            } else {
                0
            };
            let mut aborted = Vec::new();
            let (closing, stop) = {
                let mut queues = shared.queues.lock();
                if !requests.untagged_write_retries.is_empty() {
                    requests
                        .untagged_write_retries
                        .retain(|&(job, _)| queues.has_queued_chunks(job));
                }
                for _ in 0..requests.ready.len() {
                    let (slot, mut inflight) = requests.ready.pop_front().expect("ready slot");
                    if !queues.can_retry(inflight.chunk) {
                        requests.free.push(slot);
                        queues.retire_prepared_write(
                            inflight.chunk,
                            inflight.prepared_rem,
                            Err(IoError::Cancelled),
                            &mut aborted,
                        );
                    } else {
                        inflight.route =
                            self.buffers.piece_routes[usize::from(inflight.chunk.piece)];
                        requests.ready.push_back((slot, inflight));
                    }
                }

                // Only read retries remain in `requests.retries`; write retries
                // re-enter `queues.writes` so they respect read contention.
                while let Some(&inflight) = requests.retries.front() {
                    if !queues.can_retry(inflight.chunk) {
                        let inflight = requests.retries.pop_front().expect("front retry");
                        queues.finish_accounted(
                            inflight.chunk,
                            inflight.accounted_bytes,
                            inflight.done,
                            Err(IoError::Cancelled),
                            &mut aborted,
                        );
                        continue;
                    }
                    if requests.to_issue.len() + requests.to_prepare.len() >= requests.free.len()
                        || requests.to_issue.len() + requests.admitted_ready.len() >= sq_space
                    {
                        break;
                    }
                    let mut inflight = requests.retries.pop_front().expect("front retry");
                    inflight.route = self.buffers.piece_routes[usize::from(inflight.chunk.piece)];
                    requests.to_issue.push_back(inflight);
                }

                loop {
                    let can_sq = requests.to_issue.len() + requests.admitted_ready.len() < sq_space;
                    if can_sq {
                        if let Some(&(_, inflight)) = requests.ready.front() {
                            if let Some((issue_len, credit_epoch)) = queues.admit_prepared_write(
                                inflight.chunk.job,
                                inflight.prepared_rem,
                                shared.limits,
                            ) {
                                let (slot, mut inflight) = requests
                                    .ready
                                    .pop_front()
                                    .expect("front prepared write just checked");
                                inflight.route =
                                    self.buffers.piece_routes[usize::from(inflight.chunk.piece)];
                                inflight.prepared_rem -= issue_len;
                                inflight.issued_len = issue_len;
                                inflight.credit_epoch = credit_epoch;
                                requests.admitted_ready.push_back((slot, inflight));
                                continue;
                            }
                        }
                    }
                    let can_slot =
                        requests.to_issue.len() + requests.to_prepare.len() < requests.free.len();
                    if !can_sq || !can_slot {
                        break;
                    }
                    if !requests.ready.is_empty() {
                        let Some(chunk) = queues.next_read(shared.limits) else {
                            break;
                        };
                        let route = self.buffers.piece_routes[usize::from(chunk.piece)];
                        requests.to_issue.push_back(InFlight::direct(chunk, route));
                        continue;
                    }
                    match queues.next_for_ring(shared.limits, prepare_cap, |piece| {
                        self.copies.is_some()
                            && self.buffers.piece_routes[usize::from(piece)].bounced()
                    }) {
                        Some(RingWork::Issue {
                            chunk,
                            done,
                            retries,
                            credit_epoch,
                        }) => {
                            let route = self.buffers.piece_routes[usize::from(chunk.piece)];
                            let mut inflight =
                                InFlight::issued(chunk, done, route, retries, credit_epoch);
                            if chunk.direction == Direction::Write {
                                inflight.retried_without_ioprio = requests
                                    .take_untagged_write_retry(
                                        chunk.job,
                                        chunk.file_offset + done as u64,
                                    );
                            }
                            requests.to_issue.push_back(inflight);
                        }
                        Some(RingWork::PrepareBounceWrite {
                            chunk,
                            done,
                            retries,
                        }) => {
                            let route = self.buffers.piece_routes[usize::from(chunk.piece)];
                            let mut inflight =
                                InFlight::preparing_write(chunk, done, route, retries);
                            inflight.retried_without_ioprio = requests.take_untagged_write_retry(
                                chunk.job,
                                chunk.file_offset + done as u64,
                            );
                            requests.to_prepare.push_back(inflight);
                        }
                        None => break,
                    }
                }

                let closing = queues.closing();
                let stop = closing
                    && queues.drained()
                    && requests.retries.is_empty()
                    && requests.ready.is_empty()
                    && requests.admitted_ready.is_empty()
                    && requests.to_prepare.is_empty()
                    && requests.to_issue.is_empty()
                    && !requests.has_pending_outcomes()
                    && requests.copy_inflight == 0
                    && requests.kernel_inflight == 0;
                (closing, stop)
            };
            if !aborted.is_empty() {
                shared.work.notify_all();
            }
            if let Some(payload) = dispatch::report_catching(aborted) {
                return Ok(Some(payload));
            }
            if stop {
                drop(active);
                if self.wake_poll_armed {
                    self.retire_wake_poll_on(io_ring, shared, eventfd, true)?;
                }
                return Ok(None);
            }

            // Offload bounced writes to the NUMA-local copy pool first so slot
            // previews for remaining direct/read SQEs stay contiguous in `free`.
            while let Some(inflight) = requests.to_prepare.pop_front() {
                let remaining = inflight.prepared_rem;
                debug_assert_eq!(remaining, inflight.chunk.len - inflight.done);
                debug_assert_eq!(inflight.bounce_base, inflight.done);
                assert!(remaining <= self.max_io_bytes);
                let slot = requests
                    .free
                    .pop()
                    .expect("free slot reserved for bounced write");
                if !self.submit_copy_task(
                    slot,
                    Direction::Write,
                    inflight.chunk.address + inflight.bounce_base,
                    remaining,
                    inflight,
                    requests,
                ) {
                    requests.prepared_outcomes.push((
                        inflight.chunk,
                        inflight.prepared_rem,
                        Err(IoError::Os(libc::EIO)),
                    ));
                }
            }

            // Stage SQE-admitted bounce writes and remaining direct / bounced-read
            // requests before touching the SQ, keeping unsubmitted chunks in
            // `admitted_ready` / `to_issue` so RingTeardown cancels them on unwind.
            let mut staged_ready = Vec::with_capacity(requests.admitted_ready.len());
            for &(slot, inflight) in &requests.admitted_ready {
                let pool = self
                    .buffers
                    .bounce_pool
                    .as_ref()
                    .expect("bounce routes have a pool");
                let slot_offset = inflight.done - inflight.bounce_base;
                let address = pool.address() + slot * self.max_io_bytes + slot_offset;
                let remaining = inflight.issued_len;
                #[cfg(test)]
                let (address, remaining) = match &mut self.request_range {
                    Some(range) => range(inflight, address, remaining),
                    None => (address, remaining),
                };
                staged_ready.push((address, remaining));
            }

            let mut staged_addresses = Vec::with_capacity(requests.to_issue.len());
            let mut idx = 0usize;
            while idx < requests.to_issue.len() {
                let inflight = requests.to_issue[idx];
                let chunk = inflight.chunk;
                let caller_address = chunk.address + inflight.done;
                let remaining = chunk.len - inflight.done;
                let slot = requests.free[requests.free.len() - 1 - staged_addresses.len()];
                let address = if inflight.route.bounced() {
                    let pool = self
                        .buffers
                        .bounce_pool
                        .as_ref()
                        .expect("bounce routes have a pool");
                    assert!(remaining <= self.max_io_bytes);
                    if chunk.direction == Direction::Write {
                        let (copied, copy_res) = pool.copy_from_caller(
                            slot * self.max_io_bytes,
                            caller_address,
                            remaining,
                        );
                        if copied > 0 {
                            shared
                                .bounce_bytes
                                .fetch_add(copied as u64, Ordering::Relaxed);
                        }
                        if let Err(errno) = copy_res {
                            requests.to_issue.remove(idx);
                            requests.push_outcome(inflight, Err(IoError::Os(errno)));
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
            if requests.has_pending_outcomes() {
                if let Some(payload) = self.flush_outcomes(shared, requests, false) {
                    return Ok(Some(payload));
                }
                if staged_ready.is_empty() && requests.to_issue.is_empty() {
                    continue;
                }
            }
            active.with_submission(|submission| {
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
                let mut push_sqe = |slot: usize,
                                    mut inflight: InFlight,
                                    address: usize,
                                    remaining: usize| {
                    inflight.set_ioprio(&self.use_ioprio);
                    inflight.sq_sequence = self.sq_tail;
                    requests.slots[slot] = Some(inflight);
                    requests.kernel_inflight += 1;
                    let req = request(self.fd, inflight, address, remaining).user_data(slot as u64);
                    // SAFETY: caller memory or reserved bounce slot stays mapped until CQE.
                    unsafe { submission.push(&req) }.expect("the ring has an entry for every slot");
                    self.sq_tail += 1;
                    self.has_submitted = true;
                };
                for (address, remaining) in staged_ready {
                    let (slot, inflight) = requests
                        .admitted_ready
                        .pop_front()
                        .expect("admitted ready slot staged for submission");
                    push_sqe(slot, inflight, address, remaining);
                }
                for (address, remaining) in staged_addresses {
                    let inflight = requests
                        .to_issue
                        .pop_front()
                        .expect("to_issue staged for submission");
                    let slot = requests
                        .free
                        .pop()
                        .expect("free slot reserved for to_issue");
                    push_sqe(slot, inflight, address, remaining);
                }
            });
            if !self.wake_poll_armed && requests.kernel_inflight == 0 {
                if requests.copy_inflight > 0 {
                    let Some(done) = self
                        .copies
                        .as_ref()
                        .and_then(|copies| copies.wait_completed())
                    else {
                        return Err(io::Error::other("disk bounce copy pool disconnected"));
                    };
                    self.handle_copy_done(done, requests);
                }
                continue;
            }
            let sq_head_before = self.sq_head;
            self.has_submitted = true;
            let enter = active.submit_and_wait(
                #[cfg(test)]
                &mut self.wait,
                #[cfg(test)]
                &mut self.completion_batch_size,
            );
            let has_pending_sqes = active.refresh_sq_head(self.sq_tail, &mut self.sq_head);
            #[cfg(test)]
            let mut completions = active.reap_completions(self.completion_batch_size);
            #[cfg(not(test))]
            let completions = active.reap_completions();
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
                let mut inflight = requests.slots[slot]
                    .take()
                    .expect("a completion of an issued request");
                requests.kernel_inflight -= 1;
                #[cfg(test)]
                let result = match &mut self.map_completion {
                    Some(map) => map(inflight, result),
                    None => result,
                };
                #[cfg(test)]
                if let Some(on_completion) = &mut self.on_completion {
                    on_completion(shared, inflight, result);
                }
                if inflight.issued_len > 0 {
                    self.handle_prepared_write_cqe(
                        shared,
                        slot,
                        inflight,
                        result,
                        prepare_cap,
                        requests,
                    );
                    continue;
                }
                if inflight.retry_without_ioprio(result) {
                    requests.free.push(slot);
                    let credit_epoch = inflight.credit_epoch.take();
                    requests.requeue_retry(inflight, inflight.accounted_bytes, credit_epoch);
                    continue;
                }
                if !(matches!(-result, libc::EINTR | libc::EAGAIN | libc::EBUSY)
                    && inflight.retries < MAX_TRANSIENT_RETRIES)
                {
                    inflight.finish_ioprio_probe(result, &self.use_ioprio);
                }
                if inflight.route.bounced()
                    && inflight.chunk.direction == Direction::Read
                    && self.copies.is_some()
                {
                    let remaining = inflight.chunk.len - inflight.done;
                    if let Ok(n) = usize::try_from(result) {
                        if n > 0 && n <= remaining {
                            inflight.short_read_probe = (n < remaining).then(|| {
                                ShortReadProbe::from_result(
                                    self.probe_short_io(inflight.chunk, inflight.done + n),
                                )
                            });
                            if !self.submit_copy_task(
                                slot,
                                Direction::Read,
                                inflight.chunk.address + inflight.done,
                                n,
                                inflight,
                                requests,
                            ) {
                                requests.push_outcome(inflight, Err(IoError::Os(libc::EIO)));
                            }
                            continue;
                        }
                    }
                }
                let outcome = match self.data_outcome(shared, slot, inflight, result) {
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
                        match self.demote_to_bounce(inflight.chunk.piece, shared) {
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
                    Err(IoError::Short {
                        expected,
                        done,
                        eof,
                    }) => {
                        if inflight.chunk.direction == Direction::Write {
                            inflight.done = done;
                        }
                        Some(Err(IoError::Short {
                            expected,
                            done,
                            eof,
                        }))
                    }
                    outcome => Some(outcome),
                };
                requests.free.push(slot);
                if let Some(outcome) = outcome {
                    requests.push_outcome(inflight, outcome);
                } else {
                    let credit_epoch = inflight.credit_epoch.take();
                    requests.requeue_retry(inflight, inflight.accounted_bytes, credit_epoch);
                }
            }
            if let Some(error) = wake_error {
                return Err(error);
            }
            let delay = delay?;
            if let Some(payload) = self.flush_outcomes(shared, requests, true) {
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
        shared: &Shared,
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
                let (copied, copy_res) = pool.copy_to_caller(
                    slot * self.max_io_bytes,
                    inflight.chunk.address + inflight.done,
                    n,
                );
                if copied > 0 {
                    shared
                        .bounce_bytes
                        .fetch_add(copied as u64, Ordering::Relaxed);
                }
                let res = copy_res.map_err(IoError::Os);
                if res.is_ok() {
                    #[cfg(test)]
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

    fn reap_completions_on(&mut self, io_ring: &mut IoUring) -> Vec<(u64, i32)> {
        let completions = io_ring.completion();
        #[cfg(test)]
        let completions = completions.take(self.completion_batch_size);
        completions
            .map(|completion| (completion.user_data(), completion.result()))
            .collect()
    }

    fn submit_and_wait_on(&mut self, io_ring: &mut IoUring) -> io::Result<usize> {
        #[cfg(test)]
        if let Some(wait) = &mut self.wait {
            return wait(io_ring, &mut self.completion_batch_size);
        }
        // Skip the kernel doorbell when no new SQEs are queued and CQEs are ready.
        if io_ring.submission().is_empty() && !io_ring.completion().is_empty() {
            return Ok(0);
        }
        io_ring.submit_and_wait(1)
    }
}

fn wait_for_events_without_submit_on(io_ring: &IoUring) -> io::Result<usize> {
    const IORING_ENTER_GETEVENTS: u32 = 1;
    // SAFETY: to_submit == 0 instructs io_uring_enter not to consume any
    // unconsumed SQEs from the SQ ring, only to wait for the already-armed
    // PollAdd CQE on the signalled eventfd.
    unsafe {
        io_ring
            .submitter()
            .enter::<libc::sigset_t>(0, 1, IORING_ENTER_GETEVENTS, None)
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
    let fd = types::Fd(fd);
    let len = u32::try_from(remaining).expect("requests are at most 1 GiB");
    let file_offset = chunk.file_offset + inflight.done as u64;
    match (chunk.direction, inflight.route.fixed_index()) {
        (Direction::Read, Some(index)) => {
            opcode::ReadFixed::new(fd, address as *mut u8, len, index)
                .offset(file_offset)
                .ioprio(inflight.ioprio)
                .build()
        }
        (Direction::Write, Some(index)) => {
            opcode::WriteFixed::new(fd, address as *const u8, len, index)
                .offset(file_offset)
                .ioprio(inflight.ioprio)
                .build()
        }
        (Direction::Read, None) => opcode::Read::new(fd, address as *mut u8, len)
            .offset(file_offset)
            .ioprio(inflight.ioprio)
            .build(),
        (Direction::Write, None) => opcode::Write::new(fd, address as *const u8, len)
            .offset(file_offset)
            .ioprio(inflight.ioprio)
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
        let page_size = crate::memory::page_size();
        let bytes: usize = mapping_bytes
            .iter()
            .map(|bytes| bytes.div_ceil(page_size) * page_size)
            .sum();
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(
            // SAFETY: limit is valid writable storage for getrlimit.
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
    fn all_hugetlb_pieces_route_direct_unfixed_without_registering() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        let buffers = Buffers::register_with_skip_fixed(
            &input,
            &[true, true],
            DEPTH,
            MAX_IO_BYTES,
            |_| panic!("HugeTLB pieces must not invoke IORING_REGISTER_BUFFERS"),
            || panic!("unregister must not be called when nothing was registered"),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [PieceRoute::DirectUnfixed, PieceRoute::DirectUnfixed]
        );
        assert!(!buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn mixed_hugetlb_and_ordinary_pieces_register_only_ordinary_subset() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
            test_iovec(16 * ALIGNMENT, PIECE_LEN),
            test_iovec(24 * ALIGNMENT, PIECE_LEN),
        ];
        let mut seen = Vec::new();
        let buffers = Buffers::register_with_skip_fixed(
            &input,
            &[true, false, true, false],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                seen.push(
                    iovecs
                        .iter()
                        .map(|i| i.iov_base as usize)
                        .collect::<Vec<_>>(),
                );
                Ok(())
            },
            || panic!("bulk success leaves ordinary pieces registered"),
        )
        .unwrap();
        assert_eq!(seen, vec![vec![8 * ALIGNMENT, 24 * ALIGNMENT]]);
        assert_eq!(
            buffers.piece_routes,
            [
                PieceRoute::DirectUnfixed,
                PieceRoute::Fixed(0),
                PieceRoute::DirectUnfixed,
                PieceRoute::Fixed(1),
            ]
        );
        assert!(buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn mixed_hugetlb_and_efault_piece_never_probes_hugetlb() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
            test_iovec(16 * ALIGNMENT, PIECE_LEN),
        ];
        let buffers = Buffers::register_with_skip_fixed(
            &input,
            &[true, false, false],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                assert!(
                    iovecs.iter().all(|i| i.iov_base != input[0].iov_base),
                    "HugeTLB piece must never be probed or registered"
                );
                if iovecs.iter().any(|i| i.iov_base == input[1].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(buffers.piece_routes[0], PieceRoute::DirectUnfixed);
        assert_eq!(buffers.piece_routes[1], PieceRoute::BounceFixed(1));
        assert_eq!(buffers.piece_routes[2], PieceRoute::Fixed(0));
        assert!(buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_some());
    }

    #[test]
    fn mixed_hugetlb_and_ordinary_enomem_never_probes_hugetlb_and_handles_zero_fit() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
            test_iovec(16 * ALIGNMENT, 2 * PIECE_LEN),
        ];
        let buffers = Buffers::register_with_skip_fixed(
            &input,
            &[true, false, false],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                assert!(
                    iovecs.iter().all(|i| i.iov_base != input[0].iov_base),
                    "HugeTLB piece must never be probed or registered under ENOMEM"
                );
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            buffers.piece_routes,
            [
                PieceRoute::DirectUnfixed,
                PieceRoute::DirectUnfixed,
                PieceRoute::DirectUnfixed,
            ]
        );
        assert!(!buffers.registered_fixed);
        assert!(buffers.bounce_pool.is_none());
    }

    #[test]
    fn demote_to_bounce_works_on_hugetlb_direct_unfixed_with_and_without_bounce_pool() {
        let input = [
            test_iovec(ALIGNMENT, PIECE_LEN),
            test_iovec(8 * ALIGNMENT, PIECE_LEN),
        ];
        // Pure HugeTLB: no pre-existing bounce pool -> lazy BounceUnfixed.
        let mut pure = Buffers::register_with_skip_fixed(
            &input,
            &[true, true],
            DEPTH,
            MAX_IO_BYTES,
            |_| panic!("HugeTLB pieces must not register"),
            || panic!("unregister must not be called"),
        )
        .unwrap();
        pure.demote_to_bounce(0, DEPTH, MAX_IO_BYTES).unwrap();
        assert_eq!(pure.piece_routes[0], PieceRoute::BounceUnfixed);
        assert_eq!(pure.piece_routes[1], PieceRoute::DirectUnfixed);
        assert!(pure.bounce_pool.is_some());

        // Mixed HugeTLB + ordinary EFAULT: reuses the existing BounceFixed(0) pool.
        let mut mixed = Buffers::register_with_skip_fixed(
            &input,
            &[true, false],
            DEPTH,
            MAX_IO_BYTES,
            |iovecs| {
                if iovecs.iter().any(|i| i.iov_base == input[1].iov_base) {
                    return Err(io::Error::from_raw_os_error(libc::EFAULT));
                }
                Ok(())
            },
            || Ok(()),
        )
        .unwrap();
        assert_eq!(mixed.piece_routes[0], PieceRoute::DirectUnfixed);
        assert_eq!(mixed.piece_routes[1], PieceRoute::BounceFixed(0));
        mixed.demote_to_bounce(0, DEPTH, MAX_IO_BYTES).unwrap();
        assert_eq!(mixed.piece_routes[0], PieceRoute::BounceFixed(0));
    }

    #[test]
    fn real_hugetlb_mapping_routes_direct_unfixed_and_round_trips() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let _hugetlb = crate::memory::HUGETLB_TESTS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        const HUGE_LEN: usize = 4 << 20;

        // SAFETY: anonymous MAP_HUGETLB mapping owned by this test and unmapped
        // before return via the RAII guard below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                HUGE_LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB | libc::MAP_HUGE_2MB,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            // Host has no reserved 2 MiB HugeTLB pages.
            eprintln!(
                "skipping real_hugetlb_mapping_routes_direct_unfixed_and_round_trips: \
                 mmap MAP_HUGETLB unavailable ({})",
                io::Error::last_os_error()
            );
            return;
        }
        struct UnmapGuard(*mut libc::c_void, usize);
        impl Drop for UnmapGuard {
            fn drop(&mut self) {
                // SAFETY: unmapping the mapping created above after all rings close.
                unsafe {
                    libc::munmap(self.0, self.1);
                }
            }
        }
        let _guard = UnmapGuard(ptr, HUGE_LEN);
        let huge_base = ptr as usize;

        // Unprefaulted HugeTLB VMA must already report VmFlags `ht`.
        assert_eq!(
            crate::memory::hugetlb_range_kinds(&[(huge_base, HUGE_LEN)]),
            vec![HugeTlbKind::HugeTlb]
        );

        // Prefault both 2 MiB pages via `/dev/zero` `readv` so cgroup/NUMA
        // exhaustion surfaces as an error instead of `SIGBUS`.
        let base_nn = std::ptr::NonNull::new(ptr.cast::<u8>()).unwrap();
        // SAFETY: `base_nn..base_nn + HUGE_LEN` is the writable 2 MiB-aligned
        // mapping just created above and exclusively owned by `_guard`.
        if let Err(error) = unsafe { crate::memory::prefault_hugetlb_pages(base_nn, HUGE_LEN) } {
            eprintln!(
                "skipping real_hugetlb_mapping_routes_direct_unfixed_and_round_trips: \
                 HugeTLB prefault unavailable ({error})"
            );
            return;
        }
        assert_eq!(
            crate::memory::hugetlb_range_kinds(&[(huge_base, HUGE_LEN)]),
            vec![HugeTlbKind::HugeTlb]
        );

        let scratch = ScratchFile::new("real-hugetlb-unfixed");
        let file = DiskFile::create(&scratch.0, (8 << 20) as u64).unwrap();
        let pieces = Pieces::new(&[(huge_base, HUGE_LEN)]).unwrap();
        let ring = Ring::with_buffer_registration(&file, &pieces, 4, 1 << 20, |_, _| {
            panic!("HugeTLB piece must not invoke register_buffers")
        })
        .unwrap();
        assert_eq!(ring.buffers.piece_routes, [PieceRoute::DirectUnfixed]);
        assert!(!ring.buffers.registered_fixed);
        assert_eq!(ring.registration_mode(), RegistrationMode::Unregistered);
        drop(ring);

        // Mixed HugeTLB + ordinary 4 KiB mapping: HugeTLB stays DirectUnfixed
        // while ordinary memory still registers Fixed (when memlock permits).
        let ordinary = Memory::map(2 * ALIGNMENT).unwrap();
        assert_eq!(
            crate::memory::hugetlb_range_kinds(&[
                (huge_base, HUGE_LEN),
                (ordinary.address(), ordinary.size()),
            ]),
            vec![HugeTlbKind::HugeTlb, HugeTlbKind::Ordinary]
        );
        let mixed_pieces =
            Pieces::new(&[(huge_base, HUGE_LEN), (ordinary.address(), ordinary.size())]).unwrap();
        // `Pieces::new` sorts regions by virtual address; resolve indices by address.
        let (huge_idx, ord_idx) = if huge_base < ordinary.address() {
            (0, 1)
        } else {
            (1, 0)
        };
        let mixed_ring = Ring::new(&file, &mixed_pieces, 4, 1 << 20).unwrap();
        assert_eq!(
            mixed_ring.buffers.piece_routes[huge_idx],
            PieceRoute::DirectUnfixed
        );
        match mixed_ring.buffers.piece_routes[ord_idx] {
            PieceRoute::Fixed(0) => {
                assert_eq!(mixed_ring.registration_mode(), RegistrationMode::Fixed);
            }
            PieceRoute::DirectUnfixed => {
                assert_eq!(
                    mixed_ring.registration_mode(),
                    RegistrationMode::Unregistered
                );
            }
            other => panic!("unexpected route for ordinary piece: {other:?}"),
        }
        drop(mixed_ring);

        // Full Executor round-trip across both HugeTLB and ordinary pieces.
        let executor = crate::Executor::start(
            file,
            &[(huge_base, HUGE_LEN), (ordinary.address(), ordinary.size())],
            crate::ExecutorConfig {
                backend: crate::Backend::IoUring,
                queue_depth: 4,
                write_queue_depth: 2,
                max_io_bytes: 1 << 20,
                write_bytes_per_second: u64::MAX / 2,
            },
        )
        .unwrap();
        let pattern: Vec<u8> = (0..ALIGNMENT)
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();
        // SAFETY: writing within the first ALIGNMENT bytes of our HugeTLB mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), huge_base as *mut u8, ALIGNMENT);
            std::ptr::write_bytes((huge_base + ALIGNMENT) as *mut u8, 0xCC, ALIGNMENT);
        }
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                crate::Job {
                    direction: Direction::Write,
                    ios: vec![crate::Io {
                        file_offset: 0,
                        address: huge_base,
                        len: ALIGNMENT,
                    }],
                },
                move |r| {
                    let _ = tx.send(r);
                },
            )
            .unwrap();
        assert!(rx.recv().unwrap().outcome.is_ok());

        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                crate::Job {
                    direction: Direction::Read,
                    ios: vec![
                        crate::Io {
                            file_offset: 0,
                            address: huge_base + ALIGNMENT,
                            len: ALIGNMENT,
                        },
                        crate::Io {
                            file_offset: 0,
                            address: ordinary.address(),
                            len: ALIGNMENT,
                        },
                    ],
                },
                move |r| {
                    let _ = tx.send(r);
                },
            )
            .unwrap();
        assert!(rx.recv().unwrap().outcome.is_ok());
        assert_eq!(executor.stats().actual_bounce_io_bytes_total, 0);

        // SAFETY: reading back the completed ranges after job completion.
        let (huge_out, ord_out) = unsafe {
            (
                std::slice::from_raw_parts((huge_base + ALIGNMENT) as *const u8, ALIGNMENT),
                std::slice::from_raw_parts(ordinary.address() as *const u8, ALIGNMENT),
            )
        };
        assert_eq!(huge_out, pattern.as_slice());
        assert_eq!(ord_out, pattern.as_slice());
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn preclassified_hugetlb_hints_bypass_register_buffers() {
        let scratch = ScratchFile::new("preclassified-hugetlb-hints");
        let file = DiskFile::create(&scratch.0, (16 * ALIGNMENT) as u64).unwrap();
        let hinted_huge = Memory::map(2 * ALIGNMENT).unwrap();
        let hinted_ordinary = Memory::map(2 * ALIGNMENT).unwrap();
        let (huge_idx, ord_idx) = if hinted_huge.address() < hinted_ordinary.address() {
            (0, 1)
        } else {
            (1, 0)
        };
        let pieces = Pieces::new_with_skip_fixed(&[
            (hinted_huge.address(), hinted_huge.size(), true),
            (hinted_ordinary.address(), hinted_ordinary.size(), false),
        ])
        .unwrap();
        let mut seen = Vec::new();
        let ring = Ring::with_buffer_registration(&file, &pieces, 4, 1 << 20, |_, iovecs| {
            seen.push(
                iovecs
                    .iter()
                    .map(|iov| (iov.iov_base as usize, iov.iov_len))
                    .collect::<Vec<_>>(),
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen,
            vec![vec![(hinted_ordinary.address(), hinted_ordinary.size())]]
        );
        assert_eq!(
            ring.buffers.piece_routes[huge_idx],
            PieceRoute::DirectUnfixed
        );
        assert_eq!(ring.buffers.piece_routes[ord_idx], PieceRoute::Fixed(0));
        assert_eq!(ring.registration_mode(), RegistrationMode::Fixed);
        drop(ring);

        // All-HugeTLB hint skips `register_buffers` completely.
        let all_huge =
            Pieces::new_with_skip_fixed(&[(hinted_huge.address(), hinted_huge.size(), true)])
                .unwrap();
        let ring = Ring::with_buffer_registration(&file, &all_huge, 4, 1 << 20, |_, _| {
            panic!("pre-classified HugeTLB pieces must not invoke register_buffers")
        })
        .unwrap();
        assert_eq!(ring.buffers.piece_routes, [PieceRoute::DirectUnfixed]);
        assert_eq!(ring.registration_mode(), RegistrationMode::Unregistered);
    }

    #[test]
    fn a_real_efault_leaves_the_other_piece_fixed() {
        let _fixed = FIXED_BUFFER_TESTS.lock();
        let page_size = crate::memory::page_size();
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
            // SAFETY: the page lies inside `memory`, a mapping this test owns.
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
            // SAFETY: `file` owns this open descriptor.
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
        let page_size = crate::memory::page_size();
        if !has_memlock(&[page_size]) {
            return;
        }
        let mut original = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(
            // SAFETY: original is valid writable storage for getrlimit.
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
        let page_size = crate::memory::page_size();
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
        assert_eq!(
            // SAFETY: `second_addr..second_addr+HOLE` is the upper region owned by `mapping`.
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
            // SAFETY: `file` owns this open descriptor.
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
        let page_size = crate::memory::page_size();
        let first_payload = vec![0x31u8; page_size];
        let second_payload = vec![0x7eu8; page_size];

        let make_mixed_memory = || {
            let mut memory = Memory::map(2 * page_size).unwrap();
            memory.write_at(0, &first_payload);
            memory.write_at(page_size, &second_payload);
            assert_eq!(
                // SAFETY: second page is owned by `memory`.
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
            let chunk = queues
                .next(Limits {
                    depth: 4,
                    write_depth: 1,
                })
                .unwrap();
            Some(InFlight {
                sq_sequence,
                ..InFlight::direct(chunk, PieceRoute::DirectUnfixed)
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
        let page_size = crate::memory::page_size();
        let rw_len = (2 * ALIGNMENT).max(page_size);
        let file = DiskFile::create(&scratch.0, (rw_len + page_size) as u64).unwrap();
        let memory = Memory::map(page_size + rw_len).unwrap();
        // Make row 0's destination page read-only so reading into it produces a
        // real soft EFAULT (RowOutcome::Skipped, cancels sibling retries, does
        // not trip the breaker) on every filesystem.
        assert_eq!(
            // SAFETY: the page lies inside `memory`, a mapping this test owns.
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

    const TEST_TIMEOUT: Duration = Duration::from_secs(10);

    fn make_io(file_offset: u64, address: usize, len: usize) -> Io {
        Io {
            file_offset,
            address,
            len,
        }
    }

    fn make_chunk(
        direction: Direction,
        io_index: usize,
        file_offset: u64,
        address: usize,
        len: usize,
    ) -> Chunk {
        Chunk {
            job: 0,
            io_index,
            direction,
            file_offset,
            address,
            len,
            piece: 0,
        }
    }

    /// Build a `Ring` forced onto `PieceRoute::BounceUnfixed` with custom depth,
    /// max I/O size, and bounce worker count (`0` runs inline bounce copies).
    fn bounced_ring(
        file: &DiskFile,
        pieces: &Pieces,
        depth: usize,
        max_io_bytes: usize,
        bounce_workers: usize,
    ) -> Ring {
        Ring::with_buffer_ops(
            file,
            pieces,
            depth,
            max_io_bytes,
            bounce_workers,
            |_, iovecs| {
                let is_caller = |iov: &libc::iovec| {
                    pieces
                        .iter()
                        .any(|(start, _)| start == iov.iov_base as usize)
                };
                let errno = if iovecs.iter().any(is_caller) {
                    libc::EFAULT
                } else {
                    libc::ENOMEM
                };
                Err(io::Error::from_raw_os_error(errno))
            },
            |ring| ring.submitter().unregister_buffers(),
        )
        .unwrap()
    }

    fn start_ring_executor(
        file: DiskFile,
        pieces: Pieces,
        ring: Ring,
        depth: usize,
        write_depth: usize,
        max_io_bytes: usize,
    ) -> (Arc<Shared>, Executor, std::sync::Weak<DiskFile>) {
        let shared = Arc::new(Shared::new(
            Limits { depth, write_depth },
            Some(new_eventfd().unwrap()),
        ));
        let executor = Executor::new(shared.clone(), pieces, file.size(), max_io_bytes);
        let file_lifetime = spawn_ring(&executor, file, ring);
        (shared, executor, file_lifetime)
    }

    fn admit_direct(
        shared: &Shared,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
    ) -> (u64, mpsc::Receiver<JobReport>) {
        let chunks: Vec<_> = chunks.into_iter().collect();
        let count = chunks.len();
        let (tx, rx) = mpsc::channel();
        let mut queues = shared.queues.lock();
        let job = queues.admit(
            direction,
            chunks,
            Box::new(move |report| {
                let _ = tx.send(report);
            }),
            Instant::now(),
        );
        if direction == Direction::Write {
            for _ in 0..count {
                queues.release_write();
            }
        }
        (job, rx)
    }

    fn submit_wait(executor: &Executor, job: Job) -> JobReport {
        let (tx, rx) = mpsc::channel();
        executor
            .submit(job, move |report| tx.send(report).unwrap())
            .unwrap();
        rx.recv_timeout(TEST_TIMEOUT).unwrap()
    }

    /// Two-step `ring.wait` gate: parks once before work arrives (`wait_ready`),
    /// then again after `CopyPool` tasks are submitted (`go_and_wait_parked`).
    struct WaitGate {
        ready: mpsc::Receiver<()>,
        go: mpsc::Sender<()>,
        parked: mpsc::Receiver<()>,
        resume: mpsc::Sender<()>,
    }

    impl WaitGate {
        fn install(ring: &mut Ring) -> Self {
            let (ready_tx, ready) = mpsc::channel();
            let (go, go_rx) = mpsc::channel();
            let (parked_tx, parked) = mpsc::channel();
            let (resume, resume_rx) = mpsc::channel();
            let mut step = 0usize;
            ring.wait = Some(Box::new(move |ring, _| {
                step += 1;
                if step == 1 {
                    ring.submit()?;
                    ready_tx.send(()).unwrap();
                    go_rx.recv_timeout(TEST_TIMEOUT).unwrap();
                } else if step == 2 {
                    ring.submit()?;
                    parked_tx.send(()).unwrap();
                    resume_rx.recv_timeout(TEST_TIMEOUT).unwrap();
                }
                ring.submit_and_wait(1)
            }));
            Self {
                ready,
                go,
                parked,
                resume,
            }
        }

        fn wait_ready(&self) {
            self.ready.recv_timeout(TEST_TIMEOUT).unwrap();
        }

        fn go_and_wait_parked(&self) {
            self.go.send(()).unwrap();
            self.parked.recv_timeout(TEST_TIMEOUT).unwrap();
        }

        fn resume(&self) {
            self.resume.send(()).unwrap();
        }
    }

    fn wait_for_copies(copies: &std::sync::atomic::AtomicUsize, target: usize) {
        let deadline = Instant::now() + TEST_TIMEOUT;
        while copies.load(Ordering::Acquire) < target {
            assert!(Instant::now() < deadline, "timed out waiting for CopyPool");
            thread::yield_now();
        }
    }

    fn write_file_at(path: &std::path::Path, offset: u64, data: &[u8]) {
        use std::os::unix::fs::FileExt;
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .write_all_at(data, offset)
            .unwrap();
    }

    fn read_file_at(path: &std::path::Path, offset: u64, len: usize) -> Vec<u8> {
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; len];
        std::fs::File::open(path)
            .unwrap()
            .read_exact_at(&mut buf, offset)
            .unwrap();
        buf
    }

    fn read_mem(memory: &Memory, offset: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        memory.read_at(offset, &mut buf);
        buf
    }

    struct BounceFixture {
        scratch: ScratchFile,
        file: DiskFile,
        memory: Memory,
        pieces: Pieces,
    }

    impl BounceFixture {
        fn new(name: &str, file_bytes: usize, mem_bytes: usize) -> Self {
            let scratch = ScratchFile::new(name);
            let file = DiskFile::create(&scratch.0, file_bytes as u64).unwrap();
            let memory = Memory::map(mem_bytes).unwrap();
            let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
            Self {
                scratch,
                file,
                memory,
                pieces,
            }
        }
    }

    #[test]
    fn tagged_requests_retry_unsupported_priority_once() {
        // Linux SQE ABI: `ioprio` is the native-endian `u16` at byte offset 2.
        let sqe_tag = |req: &mut InFlight, flag: &AtomicBool| {
            req.set_ioprio(flag);
            let sqe = request(0, *req, ALIGNMENT, ALIGNMENT);
            // SAFETY: an SQE is 64 bytes, so the u16 at byte 2 (`ioprio`) is in bounds.
            unsafe { (&sqe as *const squeue::Entry).cast::<u16>().add(1).read() }
        };

        for (direction, priority) in [
            (Direction::Read, IOPRIO_READ),
            (Direction::Write, IOPRIO_WRITE),
        ] {
            let chunk = Chunk {
                job: 1,
                ..make_chunk(direction, 0, 0, ALIGNMENT, ALIGNMENT)
            };
            for errno in [libc::EINVAL, libc::EOPNOTSUPP] {
                let use_ioprio = AtomicBool::new(true);
                // (a) Tagged `-errno` + untagged `-errno` preserves `use_ioprio == true`.
                let mut req = InFlight::direct(chunk, PieceRoute::Fixed(0));
                assert_eq!(sqe_tag(&mut req, &use_ioprio), priority);
                assert!(req.retry_without_ioprio(-errno));
                assert!(use_ioprio.load(Ordering::Relaxed));
                assert_eq!(sqe_tag(&mut req, &use_ioprio), 0);
                assert!(!req.retry_without_ioprio(-errno));
                req.finish_ioprio_probe(-errno, &use_ioprio);
                assert!(use_ioprio.load(Ordering::Relaxed));
                assert_eq!(
                    sqe_tag(
                        &mut InFlight::direct(chunk, PieceRoute::Fixed(0)),
                        &use_ioprio
                    ),
                    priority
                );

                // (b) Tagged `-errno` + untagged success disables `use_ioprio` thereafter.
                let mut unsup = InFlight::direct(chunk, PieceRoute::Fixed(0));
                assert_eq!(sqe_tag(&mut unsup, &use_ioprio), priority);
                assert!(unsup.retry_without_ioprio(-errno));
                assert_eq!(sqe_tag(&mut unsup, &use_ioprio), 0);
                unsup.finish_ioprio_probe(ALIGNMENT as i32, &use_ioprio);
                assert!(!use_ioprio.load(Ordering::Relaxed));
                assert_eq!(
                    sqe_tag(
                        &mut InFlight::direct(chunk, PieceRoute::Fixed(0)),
                        &use_ioprio
                    ),
                    0
                );
            }
        }

        // End-to-end ring verification across direct O_DIRECT and CopyPool bounce paths.
        for (bounce, direction) in [
            (false, Direction::Read),
            (false, Direction::Write),
            (true, Direction::Read),
            (true, Direction::Write),
        ] {
            let mut fx = BounceFixture::new(
                &format!("ioprio-probe-{bounce}-{direction:?}"),
                2 * ALIGNMENT,
                2 * ALIGNMENT,
            );
            fx.memory.write_at(0, &vec![0x5c; 2 * ALIGNMENT]);
            let prio = if direction == Direction::Read {
                IOPRIO_READ
            } else {
                IOPRIO_WRITE
            };
            for (reject_tagged_only, expected_first, expected_trace) in [
                (
                    false,
                    Err(IoError::Os(libc::EINVAL)),
                    [(0, prio), (0, 0), (ALIGNMENT as u64, prio)],
                ),
                (true, Ok(()), [(0, prio), (0, 0), (ALIGNMENT as u64, 0)]),
            ] {
                let mut ring = unfixed_ring(&fx.file, &fx.pieces, bounce);
                let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
                let sink = seen.clone();
                ring.map_completion = Some(Box::new(move |inflight, result| {
                    sink.lock()
                        .push((inflight.chunk.file_offset, inflight.ioprio));
                    let fail = if reject_tagged_only {
                        inflight.ioprio != 0
                    } else {
                        inflight.chunk.file_offset == 0
                    };
                    if fail {
                        -libc::EINVAL
                    } else {
                        result
                    }
                }));
                let worker = Worker::start(ring);
                assert_eq!(
                    worker.run(
                        &fx.pieces,
                        direction,
                        make_io(0, fx.memory.address(), ALIGNMENT)
                    ),
                    expected_first
                );
                assert_eq!(
                    worker.run(
                        &fx.pieces,
                        direction,
                        make_io(ALIGNMENT as u64, fx.memory.address() + ALIGNMENT, ALIGNMENT)
                    ),
                    Ok(())
                );
                assert_eq!(*seen.lock(), expected_trace);
            }
        }
    }

    #[test]
    fn lazy_copy_pool_start_failure_propagates_without_inline_fallback_and_zero_workers_runs_inline(
    ) {
        let mut fx = BounceFixture::new(
            "lazy-copy-pool-error-propagation",
            MAX_IO_BYTES,
            MAX_IO_BYTES,
        );
        let mut ring = unfixed_ring(&fx.file, &fx.pieces, false);
        assert!(ring.buffers.bounce_pool.is_none());
        let copies = ring.bounce_copies.clone();
        let fail_spawn = Arc::new(AtomicBool::new(true));
        let fail_flag = fail_spawn.clone();
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            (
                if inflight.route == PieceRoute::DirectUnfixed {
                    0
                } else {
                    address
                },
                remaining,
            )
        }));
        ring.on_completion = Some(Box::new(move |_, _, _| {
            crate::executor::set_fail_spawn_name(
                fail_flag
                    .load(Ordering::Acquire)
                    .then(|| "ts-disk-copy-0".to_owned()),
            );
        }));
        let worker = Worker::start(ring);
        // Lazy CopyPool spawn failure surfaces `EAGAIN` without silent inline fallback.
        assert_eq!(
            worker.run(
                &fx.pieces,
                Direction::Write,
                make_io(0, fx.memory.address(), ALIGNMENT)
            ),
            Err(IoError::Os(libc::EAGAIN))
        );
        assert_eq!(copies.load(Ordering::Relaxed), 0);

        fail_spawn.store(false, Ordering::Release);
        let payload = round_trip(&worker, &fx.pieces, &mut fx.memory, 0, 71);
        assert!(copies.load(Ordering::Relaxed) >= 2);
        assert_eq!(read_file_at(&fx.scratch.0, 0, MAX_IO_BYTES), payload);
        drop(worker);

        // Explicit `bounce_workers == 0` skips CopyPool and runs inline bounce copies.
        let mut inline_ring = bounced_ring(&fx.file, &fx.pieces, DEPTH, MAX_IO_BYTES, 0);
        let inline_copies = inline_ring.bounce_copies.clone();
        let probe = Arc::new(Shared::new(
            Limits {
                depth: DEPTH,
                write_depth: DEPTH,
            },
            Some(new_eventfd().unwrap()),
        ));
        inline_ring.ensure_copy_pool(&probe).unwrap();
        assert!(inline_ring.copies.is_none());
        let inline_worker = Worker::start(inline_ring);
        let payload2 = round_trip(&inline_worker, &fx.pieces, &mut fx.memory, 0, 113);
        assert_eq!(inline_copies.load(Ordering::Relaxed), 2);
        assert_eq!(read_file_at(&fx.scratch.0, 0, MAX_IO_BYTES), payload2);
    }

    #[test]
    fn bounced_short_io_retries_read_and_write_suffixes_through_copy_pool() {
        let mut fx =
            BounceFixture::new("bounced-short-io-copy-pool", 2 * MAX_IO_BYTES, MAX_IO_BYTES);
        let mut ring = unfixed_ring(&fx.file, &fx.pieces, true);
        let copies = ring.bounce_copies.clone();
        let cancelled_offset = MAX_IO_BYTES as u64;
        ring.request_range = Some(Box::new(|inflight, address, remaining| {
            let len = if inflight.done == 0 && remaining > ALIGNMENT {
                ALIGNMENT
            } else {
                remaining
            };
            (address, len)
        }));
        ring.on_completion = Some(Box::new(move |shared, inflight, result| {
            if inflight.chunk.file_offset == cancelled_offset
                && inflight.chunk.direction == Direction::Write
                && inflight.done == 0
            {
                assert_eq!(result, ALIGNMENT as i32);
                assert!(shared.queues.lock().cancel(inflight.chunk.job).is_none());
            }
        }));
        let worker = Worker::start(ring);

        // Short write (1 pre-copy + 2 slices) + short read (2 slices + 2 post-copies).
        let payload = round_trip(&worker, &fx.pieces, &mut fx.memory, 0, 93);
        assert_eq!(copies.load(Ordering::Relaxed), 3);
        assert_eq!(read_file_at(&fx.scratch.0, 0, MAX_IO_BYTES), payload);

        // Cancelling mid-short-write retires after page 0 without issuing suffix.
        let sentinel = vec![0xaa; MAX_IO_BYTES];
        write_file_at(&fx.scratch.0, cancelled_offset, &sentinel);
        let replacement = vec![0x33; MAX_IO_BYTES];
        fx.memory.write_at(0, &replacement);
        let chunks = fx
            .pieces
            .split(
                make_io(cancelled_offset, fx.memory.address(), MAX_IO_BYTES),
                0,
                Direction::Write,
                MAX_IO_BYTES,
            )
            .unwrap();
        let (_, rx) = worker.admit(Direction::Write, chunks, true);
        let report = rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        assert_eq!(report.rows, [crate::RowOutcome::Skipped]);
        assert!(report.queued.is_some());
        let disk = read_file_at(&fx.scratch.0, cancelled_offset, MAX_IO_BYTES);
        assert_eq!(&disk[..ALIGNMENT], &replacement[..ALIGNMENT]);
        assert_eq!(&disk[ALIGNMENT..], &sentinel[ALIGNMENT..]);
    }

    #[test]
    fn foreground_reads_preempt_prepared_bounce_writes_and_close_drains_copy_pool() {
        use crate::dispatch::WRITE_CHUNK_MAX_BYTES;

        let depth = 4;
        let max_io = 2 * WRITE_CHUNK_MAX_BYTES;
        let total_bytes = 13 * max_io;
        let mut fx = BounceFixture::new("bounce-read-preempt-and-close", total_bytes, total_bytes);
        fx.memory.write_at(0, &vec![0x5a; total_bytes]);
        let mut ring = bounced_ring(&fx.file, &fx.pieces, depth, max_io, 4);
        let ring_lifetime = Arc::downgrade(&ring.bounce_copies);
        let copies = ring.bounce_copies.clone();
        let sqe_events = Arc::new(parking_lot::Mutex::new(Vec::<(Direction, usize)>::new()));
        let sqe_sink = sqe_events.clone();
        ring.request_range = Some(Box::new(move |inflight, address, remaining| {
            sqe_sink.lock().push((inflight.chunk.direction, remaining));
            (address, remaining)
        }));
        let gate = WaitGate::install(&mut ring);

        let close_offset = (12 * max_io) as u64;
        let close_triggered = Arc::new(AtomicBool::new(false));
        let close_flag = close_triggered.clone();
        ring.on_completion = Some(Box::new(move |shared, inflight, result| {
            if inflight.chunk.direction == Direction::Read
                && inflight.chunk.file_offset == close_offset
            {
                assert_eq!(result, ALIGNMENT as i32);
                close_flag.store(true, Ordering::Release);
                // Close with `kernel_inflight == 0` right before CopyPool read copy.
                let _ = shared.queues.lock().close();
            }
        }));

        let (shared, executor, file_lifetime) =
            start_ring_executor(fx.file, fx.pieces, ring, depth, depth, max_io);
        gate.wait_ready();

        let base = fx.memory.address();
        let submit = |dir: Direction, slot: usize, len: usize| {
            admit_direct(
                &shared,
                dir,
                [make_chunk(
                    dir,
                    0,
                    (slot * max_io) as u64,
                    base + slot * max_io,
                    len,
                )],
            )
        };

        // 3 x 2 MiB bounced writes: `prepare_cap = depth / 2 = 2` caps CopyPool prep.
        let (w_cancel, rx_cancel) = submit(Direction::Write, 0, max_io);
        let (_, rx_w1) = submit(Direction::Write, 1, max_io);
        let (_, rx_w2) = submit(Direction::Write, 2, max_io);
        shared.wake();
        gate.go_and_wait_parked();
        wait_for_copies(&copies, 2);
        assert_eq!(copies.load(Ordering::Relaxed), 2);
        drop(copies);
        assert!(sqe_events.lock().is_empty());

        // Cancel `w_cancel` before SQE admission and arrive with 9 x 2 MiB reads
        // into distinct Host destinations.
        assert!(shared.queues.lock().cancel(w_cancel).is_none());
        let read_rxs: Vec<_> = (0..9)
            .map(|i| submit(Direction::Read, 3 + i, max_io).1)
            .collect();
        shared.wake();
        gate.resume();

        let cancelled_rep = rx_cancel.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(cancelled_rep.outcome, Err(IoError::Cancelled));
        assert_eq!(cancelled_rep.rows, [crate::RowOutcome::Skipped]);
        assert_eq!(cancelled_rep.queued, None);
        for rx in read_rxs.into_iter().chain([rx_w1, rx_w2]) {
            assert_eq!(rx.recv_timeout(TEST_TIMEOUT).unwrap().outcome, Ok(()));
        }

        let events = sqe_events.lock().clone();
        assert_eq!(events.first().copied(), Some((Direction::Read, max_io)));
        assert!(events.contains(&(Direction::Write, WRITE_CHUNK_MAX_BYTES)));

        let close_payload = vec![0xc7; ALIGNMENT];
        write_file_at(&fx.scratch.0, close_offset, &close_payload);
        fx.memory.write_at(12 * max_io, &vec![0; ALIGNMENT]);
        let (_, rx_close) = submit(Direction::Read, 12, ALIGNMENT);
        shared.wake();
        let close_rep = rx_close.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(close_rep.outcome, Err(IoError::Cancelled));
        assert_eq!(close_rep.rows, [crate::RowOutcome::Ok]);
        assert!(close_triggered.load(Ordering::Acquire));
        assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        assert_eq!(read_mem(&fx.memory, 12 * max_io, ALIGNMENT), close_payload);
        assert!(!shared.unretired());
        assert!(ring_lifetime.upgrade().is_none());
        assert!(file_lifetime.upgrade().is_none());
    }

    #[test]
    fn failed_chunk_aborts_prepared_sibling_bounce_writes_and_keeps_first_error() {
        let scratch = ScratchFile::new("abort-ready-sibling-on-error");
        let file = DiskFile::create(&scratch.0, (2 * ALIGNMENT) as u64).unwrap();
        let sentinel = vec![0xbb; 2 * ALIGNMENT];
        std::fs::write(&scratch.0, &sentinel).unwrap();

        let mut memory = Memory::map(2 * ALIGNMENT).unwrap();
        memory.write_at(0, &vec![0x44; 2 * ALIGNMENT]);
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();

        let mut ring = bounced_ring(&file, &pieces, 4, ALIGNMENT, 4);
        let sqe_offsets = Arc::new(parking_lot::Mutex::new(Vec::<u64>::new()));
        let sqe_sink = sqe_offsets.clone();
        ring.request_range = Some(Box::new(move |inflight, address, remaining| {
            sqe_sink.lock().push(inflight.chunk.file_offset);
            (
                if inflight.chunk.file_offset == 0 {
                    0
                } else {
                    address
                },
                remaining,
            )
        }));
        let completions = ring.copy_completions.clone();
        let gate = WaitGate::install(&mut ring);
        let (shared, executor, _file_lifetime) =
            start_ring_executor(file, pieces, ring, 4, 4, ALIGNMENT);
        gate.wait_ready();

        // Chunk 0 has unmapped address `0` (CopyPool `EFAULT`), Chunk 1 is valid.
        let (_, rx) = admit_direct(
            &shared,
            Direction::Write,
            [
                make_chunk(Direction::Write, 0, 0, 0, ALIGNMENT),
                make_chunk(
                    Direction::Write,
                    1,
                    ALIGNMENT as u64,
                    memory.address() + ALIGNMENT,
                    ALIGNMENT,
                ),
            ],
        );
        shared.wake();
        gate.go_and_wait_parked();
        // Wait for both copy completions (the EFAULT chunk and the valid sibling)
        // to publish into `copies.completed` before releasing the ring thread.
        wait_for_copies(&completions, 2);
        drop(completions);
        shared.wake();
        gate.resume();

        let report = rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(report.outcome, Err(IoError::Os(libc::EFAULT)));
        assert_eq!(
            report.rows,
            [crate::RowOutcome::Skipped, crate::RowOutcome::Skipped]
        );
        assert_eq!(report.queued, None);
        assert!(sqe_offsets.lock().is_empty());
        assert_eq!(std::fs::read(&scratch.0).unwrap(), sentinel);
        assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
    }

    #[test]
    fn direct_write_retry_reenters_read_throttling_and_slices_to_one_mib() {
        use crate::dispatch::WRITE_CHUNK_MAX_BYTES;

        let depth = 4;
        let max_io = 2 * WRITE_CHUNK_MAX_BYTES;
        let total_bytes = 10 * max_io;
        let scratch = ScratchFile::new("direct-write-retry-throttled");
        let file = DiskFile::create(&scratch.0, total_bytes as u64).unwrap();
        let mut memory = Memory::map(total_bytes).unwrap();
        memory.write_at(0, &vec![0x6d; total_bytes]);
        let pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();

        let mut ring = Ring::with_buffer_registration(&file, &pieces, depth, max_io, |_, _| {
            Err(io::Error::from_raw_os_error(libc::ENOMEM))
        })
        .unwrap();
        assert_eq!(ring.buffers.piece_routes, [PieceRoute::DirectUnfixed]);

        let sqe_events = Arc::new(parking_lot::Mutex::new(Vec::<(Direction, usize)>::new()));
        let sqe_sink = sqe_events.clone();
        let cut_flag = Arc::new(AtomicBool::new(false));
        ring.request_range = Some(Box::new(move |inflight, address, remaining| {
            let actual = if inflight.chunk.direction == Direction::Write
                && !cut_flag.swap(true, Ordering::AcqRel)
            {
                // Cut initial 2 MiB direct write to 4 KiB so `2 MiB - 4 KiB` retries.
                ALIGNMENT
            } else {
                remaining
            };
            sqe_sink.lock().push((inflight.chunk.direction, actual));
            (address, actual)
        }));

        let base = memory.address();
        let read_rxs = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let read_rxs_sink = read_rxs.clone();
        let injected = Arc::new(AtomicBool::new(false));
        ring.on_completion = Some(Box::new(move |shared, inflight, result| {
            if inflight.chunk.direction == Direction::Write
                && !injected.swap(true, Ordering::AcqRel)
            {
                assert_eq!(result, ALIGNMENT as i32);
                // Admit 9 x 2 MiB foreground reads while the write suffix retries.
                *read_rxs_sink.lock() = (0..9)
                    .map(|i| {
                        admit_direct(
                            shared,
                            Direction::Read,
                            [make_chunk(
                                Direction::Read,
                                0,
                                ((1 + i) * max_io) as u64,
                                base + (1 + i) * max_io,
                                max_io,
                            )],
                        )
                        .1
                    })
                    .collect();
            }
        }));

        let (shared, executor, _file_lifetime) =
            start_ring_executor(file, pieces, ring, depth, depth, max_io);
        let (_, w_rx) = admit_direct(
            &shared,
            Direction::Write,
            [make_chunk(Direction::Write, 0, 0, base, max_io)],
        );
        shared.wake();

        let write_rep = w_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(write_rep.outcome, Ok(()));
        assert_eq!(write_rep.rows, [crate::RowOutcome::Ok]);
        let rxs = std::mem::take(&mut *read_rxs.lock());
        assert_eq!(rxs.len(), 9);
        for rx in rxs {
            assert_eq!(rx.recv_timeout(TEST_TIMEOUT).unwrap().outcome, Ok(()));
        }

        // Event 0: 4 KiB short write; Events 1..9: 16 MiB reads; then 1 MiB write slice.
        let events = sqe_events.lock().clone();
        assert_eq!(events[0], (Direction::Write, ALIGNMENT));
        assert!(events[1..9]
            .iter()
            .all(|&(dir, len)| dir == Direction::Read && len == max_io));
        assert!(events[9..].contains(&(Direction::Write, WRITE_CHUNK_MAX_BYTES)));
        assert_eq!(read_file_at(&scratch.0, 0, max_io), vec![0x6d; max_io]);
        assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
    }

    #[test]
    fn breakdown_retires_unconsumed_sliced_bounce_write_and_drains_accounting() {
        use crate::dispatch::WRITE_CHUNK_MAX_BYTES;

        let now = Instant::now();
        let limits = Limits {
            depth: 4,
            write_depth: 4,
        };
        let mut queues = Queues::default();
        let (r_tx, r_rx) = mpsc::channel();
        let read_id = queues.admit(
            Direction::Read,
            [make_chunk(
                Direction::Read,
                0,
                0,
                0,
                16 * WRITE_CHUNK_MAX_BYTES,
            )],
            Box::new(move |report| r_tx.send(report).unwrap()),
            now,
        );
        let (w_tx, w_rx) = mpsc::channel();
        let write_id = queues.admit(
            Direction::Write,
            [make_chunk(
                Direction::Write,
                0,
                (16 * WRITE_CHUNK_MAX_BYTES) as u64,
                16 * WRITE_CHUNK_MAX_BYTES,
                2 * WRITE_CHUNK_MAX_BYTES,
            )],
            Box::new(move |report| w_tx.send(report).unwrap()),
            now,
        );
        queues.release_write();

        // Consumed 16 MiB read (`sq_sequence 0 < 1`) + unconsumed 1 MiB slice of
        // a 2 MiB bounce write (`sq_sequence 1 >= 1`, 1 MiB remaining in `preparing`).
        let read_chunk = queues.next_read(limits).unwrap();
        let RingWork::PrepareBounceWrite {
            chunk: write_chunk,
            done,
            retries,
        } = queues.next_for_ring(limits, 2, |_| true).unwrap()
        else {
            panic!("expected PrepareBounceWrite");
        };
        let (issue_len, credit_epoch) = queues
            .admit_prepared_write(write_chunk.job, write_chunk.len, limits)
            .unwrap();
        assert_eq!(issue_len, WRITE_CHUNK_MAX_BYTES);
        assert!(credit_epoch.is_some());

        let mut write_inflight =
            InFlight::preparing_write(write_chunk, done, PieceRoute::BounceUnfixed, retries);
        write_inflight.prepared_rem -= issue_len;
        write_inflight.issued_len = issue_len;
        write_inflight.credit_epoch = credit_epoch;
        write_inflight.sq_sequence = 1;

        let mut slots = [
            Some(InFlight {
                sq_sequence: 0,
                ..InFlight::direct(read_chunk, PieceRoute::DirectUnfixed)
            }),
            Some(write_inflight),
        ];

        let mut finished = queues.break_down();
        retire_slots(&mut slots, 1, &mut queues, &mut finished);
        dispatch::report(finished);

        assert!(slots[0].is_some() && queues.job_unretired(read_id));
        assert_eq!(r_rx.try_recv().unwrap_err(), mpsc::TryRecvError::Empty);
        assert!(slots[1].is_none() && !queues.job_unretired(write_id));
        let write_report = w_rx.try_recv().unwrap();
        assert_eq!(write_report.outcome, Err(IoError::Cancelled));
        assert_eq!(write_report.rows, [crate::RowOutcome::Skipped]);
        assert_eq!(
            queues.pressure(now).inflight_bytes,
            (16 * WRITE_CHUNK_MAX_BYTES) as u64
        );
    }

    #[test]
    fn multi_row_split_bounced_reads_isolate_row_faults_and_complete_healthy_siblings() {
        use crate::{
            dispatch::WRITE_CHUNK_MAX_BYTES,
            RowOutcome::{Failed, Ok as RowOk, Skipped},
        };

        let mib = WRITE_CHUNK_MAX_BYTES;
        let row_bytes = 2 * mib;
        let depth = 16;
        let total_bytes = 3 * row_bytes + 2 * ALIGNMENT;
        let mut fx = BounceFixture::new(
            "multi-row-split-bounced-fault-isolation",
            total_bytes,
            total_bytes,
        );
        let mut expected = vec![0u8; total_bytes];
        for (block_idx, block) in expected.chunks_exact_mut(ALIGNMENT).enumerate() {
            let seed = ((block_idx * 53 + 19) & 0xff) as u8;
            for (i, byte) in block.iter_mut().enumerate() {
                *byte = seed.wrapping_add((i * 7) as u8);
            }
        }
        std::fs::write(&fx.scratch.0, &expected).unwrap();

        let mut ring = bounced_ring(&fx.file, &fx.pieces, depth, row_bytes, 4);
        assert_eq!(ring.buffers.piece_routes, [PieceRoute::BounceUnfixed]);
        let copies = ring.bounce_copies.clone();

        #[derive(Clone, Copy)]
        enum Mode {
            Pass,
            DeviceFaultOnRow1AndRow3,
            ShortFstatEioOnRow1,
        }
        let mode = Arc::new(parking_lot::Mutex::new(Mode::Pass));
        let map_mode = mode.clone();
        let row1_chunk2_off = (row_bytes + mib) as u64;
        let row3_off = (3 * row_bytes) as u64;
        ring.map_completion = Some(Box::new(move |inflight, result| match *map_mode.lock() {
            Mode::DeviceFaultOnRow1AndRow3 if inflight.chunk.file_offset == row1_chunk2_off => {
                -libc::ENODATA
            }
            Mode::DeviceFaultOnRow1AndRow3 if inflight.chunk.file_offset == row3_off => -libc::EIO,
            Mode::ShortFstatEioOnRow1 if inflight.chunk.file_offset == row1_chunk2_off => {
                ALIGNMENT as i32
            }
            _ => result,
        }));
        let probe_mode = mode.clone();
        let file_fd = fx.file.raw_fd();
        ring.short_io_probe = Some(Box::new(move |chunk, done| match *probe_mode.lock() {
            Mode::ShortFstatEioOnRow1 => {
                assert_eq!((chunk.io_index, done), (1, ALIGNMENT));
                Err(IoError::Os(libc::EIO))
            }
            _ => short_io(file_fd, chunk, done),
        }));

        let (_, executor, _file_lifetime) =
            start_ring_executor(fx.file, fx.pieces, ring, depth, depth / 2, row_bytes);
        let base = fx.memory.address();
        let ro_offset = row_bytes + mib;
        let mprotect_row1 = |prot| {
            assert_eq!(
                // SAFETY: the row lies inside `fx.memory`, a mapping this test owns.
                unsafe { libc::mprotect((base + ro_offset) as *mut libc::c_void, mib, prot) },
                0
            );
        };
        let make_job = |row2_off: u64, row3_off: u64| Job {
            direction: Direction::Read,
            ios: vec![
                make_io(0, base, row_bytes),
                make_io(row_bytes as u64, base + row_bytes, row_bytes),
                make_io(row2_off, base + 2 * row_bytes, row_bytes),
                make_io(row3_off, base + 3 * row_bytes, ALIGNMENT),
                make_io(
                    row3_off + ALIGNMENT as u64,
                    base + 3 * row_bytes + ALIGNMENT,
                    ALIGNMENT,
                ),
            ],
        };
        let zero_writable = |memory: &mut Memory, ro_protected: bool| {
            if ro_protected {
                memory.write_at(0, &vec![0u8; ro_offset]);
                memory.write_at(2 * row_bytes, &vec![0u8; total_bytes - 2 * row_bytes]);
            } else {
                memory.write_at(0, &vec![0u8; total_bytes]);
            }
        };

        // 1. Media faults (`-ENODATA` on Row 1 chunk 2, `-EIO` on Row 3): healthy rows succeed.
        zero_writable(&mut fx.memory, false);
        *mode.lock() = Mode::DeviceFaultOnRow1AndRow3;
        let rep1 = submit_wait(
            &executor,
            make_job(2 * row_bytes as u64, 3 * row_bytes as u64),
        );
        assert!(matches!(
            rep1.outcome,
            Err(IoError::Os(e)) if e == libc::ENODATA || e == libc::EIO
        ));
        assert_eq!(rep1.rows, [RowOk, Failed, RowOk, Failed, RowOk]);
        assert!(!executor.degraded());
        assert_eq!(copies.load(Ordering::Relaxed), 6);
        let buf = read_mem(&fx.memory, 0, total_bytes);
        assert_eq!(&buf[..ro_offset], &expected[..ro_offset]);
        assert_eq!(
            &buf[2 * row_bytes..3 * row_bytes],
            &expected[2 * row_bytes..3 * row_bytes]
        );
        assert_eq!(
            &buf[3 * row_bytes + ALIGNMENT..],
            &expected[3 * row_bytes + ALIGNMENT..]
        );

        // 2. Destination `PROT_READ` CopyPool `EFAULT` on Row 1 chunk 2 -> `Skipped`.
        *mode.lock() = Mode::Pass;
        zero_writable(&mut fx.memory, false);
        mprotect_row1(libc::PROT_READ);
        let copies_before = copies.load(Ordering::Relaxed);
        let rep2 = submit_wait(
            &executor,
            make_job(2 * row_bytes as u64, 3 * row_bytes as u64),
        );
        assert_eq!(rep2.outcome, Err(IoError::Os(libc::EFAULT)));
        assert_eq!(rep2.rows, [RowOk, Skipped, RowOk, RowOk, RowOk]);
        assert!(!executor.degraded());
        // Row 0 (2) + Row 1 chunk 1 (1) + Row 2 (2) + coalesced Rows 3&4 (1) = 6 copies.
        assert_eq!(copies.load(Ordering::Relaxed), copies_before + 6);
        let buf = read_mem(&fx.memory, 0, total_bytes);
        assert_eq!(&buf[..ro_offset], &expected[..ro_offset]);
        assert_eq!(&buf[2 * row_bytes..], &expected[2 * row_bytes..]);

        // 3. Short-read `fstat` `Os(EIO)` takes precedence over destination `EFAULT`.
        *mode.lock() = Mode::ShortFstatEioOnRow1;
        zero_writable(&mut fx.memory, true);
        let rep3 = submit_wait(
            &executor,
            make_job(2 * row_bytes as u64, 3 * row_bytes as u64),
        );
        assert_eq!(rep3.outcome, Err(IoError::Os(libc::EIO)));
        assert_eq!(rep3.rows, [RowOk, Failed, RowOk, RowOk, RowOk]);
        assert!(!executor.degraded());
        let buf = read_mem(&fx.memory, 0, total_bytes);
        assert_eq!(&buf[..ro_offset], &expected[..ro_offset]);
        assert_eq!(&buf[2 * row_bytes..], &expected[2 * row_bytes..]);

        // 4. Real short EOF on `PROT_READ` chunk takes precedence over `EFAULT` without
        // advancing the device-fault streak (already at 2), completing healthy siblings.
        *mode.lock() = Mode::Pass;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fx.scratch.0)
            .unwrap()
            .set_len((ro_offset + ALIGNMENT) as u64)
            .unwrap();
        zero_writable(&mut fx.memory, true);
        let rep4 = submit_wait(&executor, make_job(mib as u64, 0));
        assert_eq!(
            rep4.outcome,
            Err(IoError::Short {
                expected: mib,
                done: ALIGNMENT,
                eof: true,
            })
        );
        assert_eq!(rep4.rows, [RowOk, Failed, RowOk, RowOk, RowOk]);
        assert!(!executor.degraded());
        let buf = read_mem(&fx.memory, 0, total_bytes);
        assert_eq!(&buf[..ro_offset], &expected[..ro_offset]);
        assert_eq!(
            &buf[2 * row_bytes..3 * row_bytes],
            &expected[mib..mib + row_bytes]
        );
        assert_eq!(&buf[3 * row_bytes..], &expected[..2 * ALIGNMENT]);

        mprotect_row1(libc::PROT_READ | libc::PROT_WRITE);
        assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
    }

    #[test]
    fn bounce_byte_telemetry_counts_copy_pool_sliced_writes_and_zero_for_fixed() {
        use crate::dispatch::WRITE_CHUNK_MAX_BYTES;

        // 1. Fixed buffers must keep `actual_bounce_io_bytes_total == 0`.
        {
            let _fixed = FIXED_BUFFER_TESTS.lock();
            let mut fx = BounceFixture::new("bounce-telemetry-fixed", 2 * ALIGNMENT, 2 * ALIGNMENT);
            fx.memory.write_at(0, &vec![0xa5; ALIGNMENT]);
            let executor = Executor::start(
                fx.file,
                &[(fx.memory.address(), fx.memory.size())],
                crate::ExecutorConfig {
                    backend: crate::Backend::IoUring,
                    queue_depth: 2,
                    write_queue_depth: 2,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap();
            for (direction, offset) in [(Direction::Write, 0), (Direction::Read, ALIGNMENT)] {
                let rep = submit_wait(
                    &executor,
                    Job {
                        direction,
                        ios: vec![make_io(0, fx.memory.address() + offset, ALIGNMENT)],
                    },
                );
                assert_eq!(rep.outcome, Ok(()));
            }
            let stats = executor.stats();
            assert_eq!(stats.uring_registration_mode, RegistrationMode::Fixed);
            assert_eq!(stats.actual_bounce_io_bytes_total, 0);
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }

        // 2. CopyPool async 3 MiB bounce write sliced under 18 x 1 MiB foreground
        // reads is counted once (3 MiB), plus exact bytes of all bounced reads.
        {
            let (depth, write_bytes, read_chunk, read_count) =
                (4, 3 * WRITE_CHUNK_MAX_BYTES, WRITE_CHUNK_MAX_BYTES, 18usize);
            let total_bytes = write_bytes + read_count * read_chunk;
            let mut fx = BounceFixture::new(
                "bounce-telemetry-copy-pool-sliced",
                total_bytes,
                total_bytes,
            );
            fx.memory.write_at(0, &vec![0x3c; write_bytes]);
            let mut ring = bounced_ring(&fx.file, &fx.pieces, depth, write_bytes, 4);
            assert_eq!(ring.registration_mode(), RegistrationMode::Unregistered);
            let copies = ring.bounce_copies.clone();
            let write_sqe_lens = Arc::new(parking_lot::Mutex::new(Vec::<usize>::new()));
            let sink = write_sqe_lens.clone();
            ring.request_range = Some(Box::new(move |inflight, address, remaining| {
                if inflight.chunk.direction == Direction::Write {
                    sink.lock().push(remaining);
                }
                (address, remaining)
            }));
            let gate = WaitGate::install(&mut ring);
            let (shared, executor, _file_lifetime) =
                start_ring_executor(fx.file, fx.pieces, ring, depth, depth, write_bytes);
            gate.wait_ready();

            let base = fx.memory.address();
            let (_, w_rx) = admit_direct(
                &shared,
                Direction::Write,
                [make_chunk(Direction::Write, 0, 0, base, write_bytes)],
            );
            shared.wake();
            gate.go_and_wait_parked();
            wait_for_copies(&copies, 1);
            assert_eq!(copies.load(Ordering::Relaxed), 1);
            assert!(write_sqe_lens.lock().is_empty());

            let read_rxs: Vec<_> = (0..read_count)
                .map(|idx| {
                    let off = write_bytes + idx * read_chunk;
                    admit_direct(
                        &shared,
                        Direction::Read,
                        [make_chunk(
                            Direction::Read,
                            0,
                            off as u64,
                            base + off,
                            read_chunk,
                        )],
                    )
                    .1
                })
                .collect();
            shared.wake();
            gate.resume();

            for rx in read_rxs.into_iter().chain([w_rx]) {
                assert_eq!(rx.recv_timeout(TEST_TIMEOUT).unwrap().outcome, Ok(()));
            }
            let slices = write_sqe_lens.lock().clone();
            assert!(slices.len() >= 2 && slices.contains(&WRITE_CHUNK_MAX_BYTES));
            assert_eq!(slices.iter().sum::<usize>(), write_bytes);
            assert_eq!(copies.load(Ordering::Relaxed), 1 + read_count);
            assert_eq!(
                executor.stats().actual_bounce_io_bytes_total,
                (write_bytes + read_count * read_chunk) as u64
            );

            // Read back the 3 MiB bounced write to verify data and read accounting.
            let verify_rep = submit_wait(
                &executor,
                Job {
                    direction: Direction::Read,
                    ios: vec![make_io(0, base + write_bytes, write_bytes)],
                },
            );
            assert_eq!(verify_rep.outcome, Ok(()));
            assert_eq!(
                read_mem(&fx.memory, write_bytes, write_bytes),
                vec![0x3c; write_bytes]
            );
            assert_eq!(
                executor.stats().actual_bounce_io_bytes_total,
                (2 * write_bytes + read_count * read_chunk) as u64
            );
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }

        // 3. Inline bounce mode (`bounce_workers == 0`) also counts exact bytes.
        {
            let mut fx = BounceFixture::new(
                "bounce-telemetry-inline",
                2 * MAX_IO_BYTES,
                2 * MAX_IO_BYTES,
            );
            fx.memory.write_at(0, &vec![0x7e; MAX_IO_BYTES]);
            let worker = Worker::start(bounced_ring(&fx.file, &fx.pieces, DEPTH, MAX_IO_BYTES, 0));
            for (direction, offset, expected_total) in [
                (Direction::Write, 0, MAX_IO_BYTES as u64),
                (Direction::Read, MAX_IO_BYTES, (2 * MAX_IO_BYTES) as u64),
            ] {
                worker
                    .run(
                        &fx.pieces,
                        direction,
                        make_io(0, fx.memory.address() + offset, MAX_IO_BYTES),
                    )
                    .unwrap();
                assert_eq!(
                    worker.shared.bounce_bytes.load(Ordering::Relaxed),
                    expected_total
                );
            }
        }
    }

    #[test]
    fn coalesced_submit_merges_sqes_and_isolates_mid_chunk_faults() {
        use crate::{
            dispatch::WRITE_CHUNK_MAX_BYTES,
            RowOutcome::{Failed, Ok as RowOk},
        };

        const MIB: usize = WRITE_CHUNK_MAX_BYTES;
        const BLOCK: usize = 16 * 1024;

        // 1. 256 x 16 KiB via `Executor::submit` coalesces into 1 x 4 MiB write SQE
        // and 4 x 1 MiB read SQEs with exact round-trip payload.
        {
            let total = 4 * MIB;
            let mut fx = BounceFixture::new("coalesce-submit-256x16k", total, total);
            let expected: Vec<u8> = (0..total)
                .map(|i| (i.wrapping_mul(29).wrapping_add(i >> 14)) as u8)
                .collect();
            fx.memory.write_at(0, &expected);

            let mut ring = unfixed_ring(&fx.file, &fx.pieces, false);
            let sqes = Arc::new(parking_lot::Mutex::new(
                Vec::<(Direction, u64, usize)>::new(),
            ));
            let sink = sqes.clone();
            ring.request_range = Some(Box::new(move |inflight, address, remaining| {
                sink.lock().push((
                    inflight.chunk.direction,
                    inflight.chunk.file_offset,
                    remaining,
                ));
                (address, remaining)
            }));
            let (shared, executor, _file_lifetime) =
                start_ring_executor(fx.file, fx.pieces, ring, 8, 4, total);
            let base = fx.memory.address();
            let ios: Vec<_> = (0..256)
                .map(|i| make_io((i * BLOCK) as u64, base + i * BLOCK, BLOCK))
                .collect();

            // `start_ring_executor` has no pacer thread; release write chunk directly.
            let (w_tx, w_rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: ios.clone(),
                    },
                    move |rep| w_tx.send(rep).unwrap(),
                )
                .unwrap();
            shared.queues.lock().release_write();
            shared.wake();
            let w_rep = w_rx.recv_timeout(TEST_TIMEOUT).unwrap();
            assert_eq!(w_rep.outcome, Ok(()));
            assert_eq!(w_rep.rows, vec![RowOk; 256]);
            assert_eq!(*sqes.lock(), vec![(Direction::Write, 0, total)]);

            sqes.lock().clear();
            fx.memory.write_at(0, &vec![0u8; total]);
            let r_rep = submit_wait(
                &executor,
                Job {
                    direction: Direction::Read,
                    ios,
                },
            );
            assert_eq!(r_rep.outcome, Ok(()));
            assert_eq!(r_rep.rows, vec![RowOk; 256]);
            assert_eq!(
                *sqes.lock(),
                (0..4)
                    .map(|i| (Direction::Read, (i * MIB) as u64, MIB))
                    .collect::<Vec<_>>()
            );
            assert_eq!(read_mem(&fx.memory, 0, total), expected);
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }

        // 2. Mid-chunk `-ENODATA` on row 31 of a 64 x 16 KiB (1 MiB) coalesced read
        // isolates only row 31 while completing all 63 siblings (including a transient
        // `-EAGAIN` retry on row 40 after row 31 failed) and counting fault_streak once
        // per job, on both direct `io_uring` and `CopyPool` bounce paths.
        for bounced in [false, true] {
            let mut fx = BounceFixture::new(&format!("coalesce-mid-fault-{bounced}"), MIB, MIB);
            let expected: Vec<u8> = (0..MIB)
                .map(|i| (i.wrapping_mul(43).wrapping_add(i >> 10)) as u8)
                .collect();
            std::fs::write(&fx.scratch.0, &expected).unwrap();

            let mut ring = if bounced {
                bounced_ring(&fx.file, &fx.pieces, 8, MIB, 4)
            } else {
                unfixed_ring(&fx.file, &fx.pieces, false)
            };
            let bad_row = 31usize;
            let retry_row = 40usize;
            let bad_off = (bad_row * BLOCK) as u64;
            let retry_off = (retry_row * BLOCK) as u64;
            let retried_once = Arc::new(AtomicBool::new(false));
            let retried_flag = retried_once.clone();
            let sqe_lens = Arc::new(parking_lot::Mutex::new(Vec::<usize>::new()));
            let len_sink = sqe_lens.clone();
            ring.request_range = Some(Box::new(move |_, address, remaining| {
                len_sink.lock().push(remaining);
                (address, remaining)
            }));
            ring.map_completion = Some(Box::new(move |inflight, result| {
                if inflight.chunk.len == MIB || inflight.chunk.file_offset == bad_off {
                    -libc::ENODATA
                } else if inflight.chunk.file_offset == retry_off
                    && !retried_flag.swap(true, Ordering::AcqRel)
                {
                    -libc::EAGAIN
                } else {
                    result
                }
            }));

            let (_, executor, _file_lifetime) =
                start_ring_executor(fx.file, fx.pieces, ring, 8, 4, MIB);
            let base = fx.memory.address();
            let ios: Vec<_> = (0..64)
                .map(|i| make_io((i * BLOCK) as u64, base + i * BLOCK, BLOCK))
                .collect();
            let mut expected_rows = vec![RowOk; 64];
            expected_rows[bad_row] = Failed;

            for attempt in 0..4 {
                fx.memory.write_at(0, &vec![0u8; MIB]);
                retried_once.store(false, Ordering::Release);
                sqe_lens.lock().clear();
                let rep = submit_wait(
                    &executor,
                    Job {
                        direction: Direction::Read,
                        ios: ios.clone(),
                    },
                );
                assert_eq!(rep.outcome, Err(IoError::Os(libc::ENODATA)));
                assert_eq!(rep.rows, expected_rows);
                assert_eq!(executor.degraded(), attempt == 3);
                let lens = sqe_lens.lock().clone();
                assert_eq!(lens[0], MIB);
                assert_eq!(lens[1..].len(), 65);
                assert!(lens[1..].iter().all(|&len| len == BLOCK));
                let actual = read_mem(&fx.memory, 0, MIB);
                for row in 0..64 {
                    if row != bad_row {
                        let lo = row * BLOCK;
                        assert_eq!(&actual[lo..lo + BLOCK], &expected[lo..lo + BLOCK]);
                    }
                }
            }
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }
    }

    #[test]
    fn coalesced_write_terminal_short_write_credits_completed_prefix_rows() {
        let len = 3 * ALIGNMENT;
        let ios_for = |base: usize| -> Vec<Io> {
            (0..3)
                .map(|i| make_io((i * ALIGNMENT) as u64, base + i * ALIGNMENT, ALIGNMENT))
                .collect()
        };

        // 1. Direct (non-sliced) coalesced write returning terminal 4.5 KiB short count.
        {
            let mut fx = BounceFixture::new("direct-write-short-prefix", len, len);
            fx.memory.write_at(0, &vec![0x55; len]);
            let mut ring = Ring::with_buffer_registration(&fx.file, &fx.pieces, 4, len, |_, _| {
                Err(io::Error::from_raw_os_error(libc::ENOMEM))
            })
            .unwrap();
            assert_eq!(ring.buffers.piece_routes, [PieceRoute::DirectUnfixed]);
            ring.map_completion = Some(Box::new(|inflight, result| {
                if inflight.chunk.direction == Direction::Write && result > 0 {
                    (ALIGNMENT + 512) as i32
                } else {
                    result
                }
            }));
            let (shared, executor, _file_lifetime) =
                start_ring_executor(fx.file, fx.pieces, ring, 4, 2, len);
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: ios_for(fx.memory.address()),
                    },
                    move |report| tx.send(report).unwrap(),
                )
                .unwrap();
            shared.queues.lock().release_write();
            shared.wake();
            let rep = rx.recv_timeout(TEST_TIMEOUT).unwrap();
            assert_eq!(
                rep.outcome,
                Err(IoError::Short {
                    expected: len,
                    done: ALIGNMENT + 512,
                    eof: false,
                })
            );
            assert_eq!(
                rep.rows,
                [
                    crate::RowOutcome::Ok,
                    crate::RowOutcome::Failed,
                    crate::RowOutcome::Failed,
                ]
            );
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }

        // 2. Bounce-prepared (CopyPool) coalesced write returning terminal 4.5 KiB short count.
        {
            let mut fx = BounceFixture::new("bounce-write-short-prefix", len, len);
            fx.memory.write_at(0, &vec![0x66; len]);
            let mut ring = bounced_ring(&fx.file, &fx.pieces, 4, len, 2);
            ring.map_completion = Some(Box::new(|inflight, result| {
                if inflight.chunk.direction == Direction::Write && result > 0 {
                    (ALIGNMENT + 512) as i32
                } else {
                    result
                }
            }));
            let (shared, executor, _file_lifetime) =
                start_ring_executor(fx.file, fx.pieces, ring, 4, 2, len);
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: ios_for(fx.memory.address()),
                    },
                    move |report| tx.send(report).unwrap(),
                )
                .unwrap();
            shared.queues.lock().release_write();
            shared.wake();
            let rep = rx.recv_timeout(TEST_TIMEOUT).unwrap();
            assert_eq!(
                rep.outcome,
                Err(IoError::Short {
                    expected: len,
                    done: ALIGNMENT + 512,
                    eof: false,
                })
            );
            assert_eq!(
                rep.rows,
                [
                    crate::RowOutcome::Ok,
                    crate::RowOutcome::Failed,
                    crate::RowOutcome::Failed,
                ]
            );
            assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
        }
    }

    #[test]
    fn fatal_ring_teardown_closes_admission_before_joining_copy_pool() {
        let len = 2 * ALIGNMENT;
        let mut fx = BounceFixture::new("teardown-admission-before-join", len, len);
        fx.memory.write_at(0, &vec![0x33; len]);
        let mut ring = bounced_ring(&fx.file, &fx.pieces, 4, ALIGNMENT, 1);

        let shared = Arc::new(Shared::new(
            Limits {
                depth: 4,
                write_depth: 2,
            },
            Some(new_eventfd().unwrap()),
        ));
        let bounce_pool = ring.buffers.bounce_pool.as_ref().unwrap().clone();
        let (copy_started_tx, copy_started_rx) = mpsc::channel();
        let (copy_release_tx, copy_release_rx) = mpsc::channel();
        let copy_started_tx = parking_lot::Mutex::new(Some(copy_started_tx));
        let copy_release_rx = parking_lot::Mutex::new(copy_release_rx);
        let hook: crate::bounce::TaskHook = Arc::new(move |_| {
            if let Some(tx) = copy_started_tx.lock().take() {
                let _ = tx.send(());
            }
            let _ = copy_release_rx.lock().recv();
        });
        ring.copies = Some(
            CopyPool::start_with_hook(
                bounce_pool,
                shared.clone(),
                1,
                4,
                ring.bounce_copies.clone(),
                ring.copy_completions.clone(),
                hook,
            )
            .unwrap(),
        );
        let wait_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wait_calls_hook = wait_calls.clone();
        ring.wait = Some(Box::new(move |io_ring, _| {
            let call = wait_calls_hook.fetch_add(1, Ordering::AcqRel);
            if call == 0 {
                // First enter: wait for the submitted write to wake the ring.
                return io_ring.submit_and_wait(1);
            }
            // Once the write copy is actively blocked inside CopyPool, fail
            // enter fatally so RingTeardown runs while CopyPool is busy.
            copy_started_rx.recv_timeout(TEST_TIMEOUT).unwrap();
            Err(io::Error::from_raw_os_error(libc::EBADF))
        }));

        let executor = Executor::new(shared.clone(), fx.pieces, fx.file.size(), ALIGNMENT);
        let file = Arc::new(fx.file);
        executor.spawn_ring(file, ring).unwrap();

        let (write_tx, write_rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![make_io(0, fx.memory.address(), ALIGNMENT)],
                },
                move |report| write_tx.send(report).unwrap(),
            )
            .unwrap();
        shared.queues.lock().release_write();
        shared.wake();

        // Wait until fatal teardown marks queues broken BEFORE CopyPool joins.
        let deadline = Instant::now() + TEST_TIMEOUT;
        while !executor.broken() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for fatal teardown to mark queues broken"
            );
            thread::yield_now();
        }
        // Admission must already be closed while the copy worker is still blocked.
        assert_eq!(
            executor.submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![make_io(
                        ALIGNMENT as u64,
                        fx.memory.address() + ALIGNMENT,
                        ALIGNMENT,
                    )],
                },
                |_| {},
            ),
            Err(SubmitError::Closed),
        );
        // Active copy callback must stay deferred until after CopyPool joins so
        // the caller's buffer owner remains held while the copy worker runs.
        assert!(matches!(
            write_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));

        copy_release_tx.send(()).unwrap();
        let report = write_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        let err = executor.close(TEST_TIMEOUT).unwrap_err();
        assert_eq!(err, CloseError::BackendBreakdown);
        assert!(err.is_memory_safe_to_unmap());
    }

    fn kernel_supports_register_ring_fd() -> bool {
        let mut probe_ring = IoUring::new(2).expect("probe io_uring");
        let (mut submitter, _sq, _cq) = probe_ring.split();
        match retry_eintr(|| submitter.register_ring_fd()) {
            Ok(()) => {
                let _ = retry_eintr(|| submitter.unregister_ring_fd());
                true
            }
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(
                        libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP | libc::EPERM | libc::EACCES
                    )
                ) =>
            {
                false
            }
            Err(error) => panic!("unexpected register_ring_fd probe error: {error}"),
        }
    }

    #[test]
    fn split_ring_and_registered_ring_fd_round_trip() {
        let mut fx = BounceFixture::new("split-ring-fd", 4 * ALIGNMENT, 4 * ALIGNMENT);
        let ring = match Ring::new(&fx.file, &fx.pieces, 4, 2 * ALIGNMENT) {
            Ok(ring) => ring,
            Err(error) if matches!(error.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) => {
                return;
            }
            Err(error) => panic!("Ring::new failed unexpectedly: {error}"),
        };
        let ring_fd_registered = ring.ring_fd_registered.clone();
        let (shared, executor, _file_lifetime) =
            start_ring_executor(fx.file, fx.pieces, ring, 4, 2, 2 * ALIGNMENT);
        let pattern: Vec<u8> = (0..2 * ALIGNMENT).map(|i| (i % 251) as u8).collect();
        fx.memory.write_at(0, &pattern);
        let base = fx.memory.address();
        let (w_tx, w_rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![make_io(0, base, 2 * ALIGNMENT)],
                },
                move |report| w_tx.send(report).unwrap(),
            )
            .unwrap();
        // `start_ring_executor` has no pacer thread; release the write chunk directly.
        shared.queues.lock().release_write();
        shared.wake();
        let write_rep = w_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert_eq!(write_rep.outcome, Ok(()));
        let read_rep = submit_wait(
            &executor,
            Job {
                direction: Direction::Read,
                ios: vec![make_io(0, base + 2 * ALIGNMENT, 2 * ALIGNMENT)],
            },
        );
        assert_eq!(read_rep.outcome, Ok(()));
        assert_eq!(read_mem(&fx.memory, 2 * ALIGNMENT, 2 * ALIGNMENT), pattern);
        // Verify worker registration matches independent kernel support probe
        // (true on Linux >= 5.18, false with fallback on older kernels).
        assert_eq!(
            ring_fd_registered.load(Ordering::Acquire),
            kernel_supports_register_ring_fd(),
        );
        assert_eq!(executor.close(TEST_TIMEOUT), Ok(()));
    }
}
