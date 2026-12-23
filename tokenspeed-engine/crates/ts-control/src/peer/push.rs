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

//! Peer pushes of a holder's Disk pages (`docs/rfcs/0006-disk-tier.md`, Peer
//! sharing): a reader cannot read a page off the holder's drive, so it asks
//! the holder rank of its own index to push it. The holder reads each block
//! with its Disk executor into a slot of a staging ring registered with that
//! executor and the transfer engine, and writes the block's fields into the
//! reader's landing as soon as the read completes, so drive reads and network
//! writes overlap. Neither side's scheduler takes part.
//!
//! Every rank runs one endpoint ([`PushEndpoint`]): it receives the pushes a
//! holder serves and the answers its own reads wait for. A push ends with
//! one answer: done, with whether every block landed. A reader that stops
//! waiting cancels it on the same channel; the holder answers once the
//! job's writes retired, and posts none past the job's budget either way,
//! so the reader's quarantine of a failed landing outlasts every write
//! (`landing::Timeouts`).

use std::{
    collections::{HashMap, HashSet, VecDeque},
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use parking_lot::{Condvar, Mutex};
use ts_disk::{Executor, Memory};
use ts_l3::HostLayout;
use ts_pd::{NetError, Sockets};
use ts_scheduler::profile::{self, Lanes};
use ts_scheduler::{PeerPageView, PeerTier};
use ts_wire::peer::{transfer_timeout, MAX_WINDOW_ROWS};

use crate::{
    codec::{Reader, Writer},
    peer::{
        geometry::Spans,
        net::split_endpoint,
        push_stream::{
            self, ChunkCache, ChunkKey, ChunkLease, Event, EventSender, WriteResult, Writes,
        },
    },
};

pub use crate::peer::push_stream::{PushStats, SubchunkVerifier, PUSH_SUBCHUNK_BYTES};

/// Disk push authorized by a holder incarnation, epoch, offer ID, and allocation generation.
const PUSH_V3: &[u8] = b"P3";
const LEGACY_PUSH: &[u8] = b"p";
const CANCEL: &[u8] = b"c";
const CANCEL_EPOCH: &[u8] = b"C";
const DONE: &[u8] = b"d";
const CANCELLED: &[u8] = b"x";
const UNKNOWN: &[u8] = b"u";

/// How often a multi-holder push polls the reader's seal flag and cancel timers.
const SEAL_POLL_INTERVAL: Duration = Duration::from_millis(20);
/// Grace window before an unacknowledged multi-holder cancel signals early freeze
/// so the business request falls back locally while cancels retry in background.
const CANCEL_FREEZE_WAIT: Duration = Duration::from_secs(1);
/// Initial retry interval for unacknowledged cancels, doubling up to `CANCEL_RETRY_MAX`.
const CANCEL_RETRY_INITIAL: Duration = Duration::from_millis(250);
const CANCEL_RETRY_MAX: Duration = Duration::from_secs(5);
/// Upper bound on background cancel retries before concluding the holder is
/// permanently gone (e.g. crashed/restarted onto a new ephemeral port) and
/// resolving as `PushOutcome::Unknown` so the landing stays safely frozen
/// without leaking reader state or spinning forever.
const CANCEL_RETRY_BUDGET: Duration = Duration::from_secs(60);
/// Base accept window, including transit slack. Long transfers extend it
/// with the window bound to their offer before authorization.
const OFFER_PUSH_ACCEPT_WINDOW: Duration = Duration::from_secs(35);
/// Base absolute submission deadline past `activate_offer`, extended along with
/// negotiated multi-GiB offer submission windows.
const OFFER_PUSH_DEADLINE: Duration = Duration::from_secs(45);

/// One field copy of a pushed block: `length` bytes at `offset` within the
/// holder's Disk block, to the reader's `address`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushSpan {
    /// From the block's start.
    pub offset: u64,
    /// Where it lands on the reader.
    pub address: u64,
    /// Its bytes.
    pub length: u64,
}

/// One Disk block to push: its group, its block id on the holder, its
/// allocation generation, and its fields' copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushItem {
    /// The cache group, by index.
    pub group: u32,
    /// The holder's Disk block id.
    pub block: i32,
    /// Generation of this allocation on the holder.
    pub slot_gen: u64,
    /// The copies.
    pub spans: Vec<PushSpan>,
}

/// What moves a push's bytes: the transfer engine's WRITEs from the holder's
/// staging ring to the reader's registered memory.
pub trait PageWriter: Send + Sync {
    /// Retain native registrations after an unretired transfer.
    fn quarantine(&self) {}

    /// Concurrent writes a single push may submit while holding read-ahead slots.
    /// Writers sharing per-session staging can limit this without stalling other sessions.
    fn write_depth(&self) -> NonZeroUsize {
        NonZeroUsize::MAX
    }

    /// Copy `spans` (local sources, the peer's destinations) into the memory
    /// registered under `session`; returns once every copy retired, or the
    /// failure.
    fn write(&self, session: &str, spans: &Spans) -> Result<(), String>;

    /// A writer with positive retirement evidence can return a clean failure.
    fn write_with_retirement(&self, session: &str, spans: &Spans) -> Result<(), WriteFailure> {
        self.write(session, spans).map_err(|reason| WriteFailure {
            reason,
            retired: false,
        })
    }
}

/// A failed write and the transport's evidence about its DMA lifetime.
pub struct WriteFailure {
    /// Reason the copy failed.
    pub reason: String,
    /// All native writes have stopped accessing both buffers.
    pub retired: bool,
}

/// The transfer engine's one-sided WRITEs.
pub struct EngineWriter(pub Arc<ts_mooncake::Engine>);

impl PageWriter for EngineWriter {
    fn quarantine(&self) {
        self.0.quarantine();
    }

    fn write(&self, session: &str, spans: &Spans) -> Result<(), String> {
        self.0
            .write(session, &spans.sources, &spans.destinations, &spans.lengths)
            .map_err(|error| error.to_string())
    }
}

/// One holder rank's Disk push request within a multi-holder transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushTarget {
    /// The holder rank's push endpoint.
    pub endpoint: String,
    /// This member's transfer session, which the holder writes into.
    pub session: String,
    /// Expected holder incarnation authorizing `offer_id`.
    pub holder_incarnation: u64,
    /// The holder cache epoch negotiated for this offer.
    pub holder_epoch: u64,
    /// The offer id authorizing this push on the holder.
    pub offer_id: u64,
    /// The Disk blocks and destination spans to push.
    pub items: Vec<PushItem>,
}

impl PushTarget {
    /// Payload bytes this target pushes.
    pub fn bytes(&self) -> Result<u64, PushError> {
        requested_bytes(&self.items)
    }
}

/// Retirement evidence for one or more holder Disk pushes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PushOutcome {
    /// Every pushed block landed and every remote write retired.
    Complete,
    /// Not all blocks landed, but every holder proved no writes remain in
    /// flight (or nothing was submitted).
    Aborted(String),
    /// Retirement could not be established (a remote write failed or a
    /// cancellation went unacknowledged). Keep landing and source pinned.
    Unknown(String),
}

/// What a reader's reads push through: its endpoint, in production.
pub trait PagePusher: Send + Sync {
    /// Ask the holder rank at `endpoint` to push `items` into the memory
    /// registered under `session` within `budget`; returns once the holder
    /// answered, or, past the budget, once it acknowledged a cancellation or
    /// that wait ended too.
    fn push(
        &self,
        offer: (u64, u64, u64),
        endpoint: &str,
        session: &str,
        budget: Duration,
        items: Vec<PushItem>,
    ) -> Result<(), String>;

    /// Run one or more Disk pushes under a shared cancellation flag and
    /// submission deadline, distinguishing cleanly retired aborts from unknown
    /// remote write retirement.
    fn push_many(
        &self,
        targets: Vec<PushTarget>,
        budget: Duration,
        submit_until: Instant,
        sealed: &AtomicBool,
    ) -> PushOutcome {
        for target in targets {
            if sealed.load(Ordering::SeqCst) || Instant::now() >= submit_until {
                return PushOutcome::Aborted("peer push sealed before submission".to_owned());
            }
            let remaining = submit_until.saturating_duration_since(Instant::now());
            let job_budget = budget.min(remaining);
            if job_budget.is_zero() {
                return PushOutcome::Aborted("peer push submission window elapsed".to_owned());
            }
            if let Err(error) = self.push(
                (
                    target.holder_incarnation,
                    target.holder_epoch,
                    target.offer_id,
                ),
                &target.endpoint,
                &target.session,
                job_budget,
                target.items,
            ) {
                return PushOutcome::Unknown(error);
            }
        }
        if sealed.load(Ordering::SeqCst) {
            PushOutcome::Aborted("peer push sealed".to_owned())
        } else {
            PushOutcome::Complete
        }
    }

    /// Authorize holder-side Disk pushes tagged with `(incarnation, epoch, offer_id)`
    /// once the offer's blocks are pinned on this member.
    /// Authorize pushes for the negotiated submission window.
    fn activate_offer_for(
        &self,
        _incarnation: u64,
        _epoch: u64,
        _offer_id: u64,
        _pages: &[PeerPageView],
        _submit_window: Duration,
    ) {
    }

    /// Revoke authorization for `(incarnation, epoch, offer_id)` and signal any
    /// queued/in-flight holder-side Disk pushes tagged with it to stop. Returns
    /// `true` when each push is drained or has crossed its revoked-access bound
    /// and the scheduler can release this offer's Disk pins.
    fn cancel_offer(&self, _incarnation: u64, _epoch: u64, _offer_id: u64) -> bool {
        true
    }

    /// Holder push statistics, when this pusher owns an endpoint.
    fn push_stats(&self) -> PushStats {
        PushStats::default()
    }

    /// Whether this endpoint's holder can currently serve Disk-tier pushes.
    /// Returns `false` if no Disk holder is attached, the Disk executor broke,
    /// or the unknown-retirement fence overflowed and quarantined Disk serving.
    fn can_serve_disk(&self) -> bool {
        true
    }

    /// Start one or more Disk pushes without blocking the caller thread.
    /// Sets `cancelling` to `true` once an unacknowledged cancel exceeds its
    /// grace period (so the reader can freeze early and fall back locally while
    /// cancels retry in the background) and invokes `finish` once every holder
    /// reports completion, clean abort, or unknown write retirement.
    fn start_push_many(
        &self,
        targets: Vec<PushTarget>,
        budget: Duration,
        submit_until: Instant,
        sealed: Arc<AtomicBool>,
        _cancelling: Arc<AtomicBool>,
        finish: Box<dyn FnOnce(PushOutcome) + Send>,
    ) {
        let outcome = self.push_many(targets, budget, submit_until, &sealed);
        finish(outcome);
    }

    /// Wake the outgoing push dispatcher so newly sealed requests enter
    /// cancellation immediately without waiting for the poll interval.
    fn wake_outgoing(&self) {}
}

/// A holder rank's Disk pages, as its pushes read them.
pub struct PushSource {
    /// The rank's Disk executor; the staging ring is registered with it.
    pub executor: Arc<Executor>,
    /// Where a Disk block lies in the file: packed like the Host pool.
    pub disk_layout: HostLayout,
    /// Drop the writer before the ring so Mooncake can unregister it before
    /// ACL frees the host memory.
    pub writer: Arc<dyn PageWriter>,
    /// The staging ring, registered with the executor and the transfer
    /// engine.
    pub ring: Arc<Memory>,
    /// Bytes of one slot, at least the largest sub-chunk, a multiple of the
    /// direct-I/O alignment.
    pub slot_bytes: usize,
    /// Slots reserved at the end of the ring for gathering strided slices.
    pub pack_slots: usize,
    /// Maximum outstanding sub-chunks per job, further bounded by the ring.
    pub read_ahead: usize,
    /// Optional seal verifier, called before publishing a disk completion.
    pub verifier: Option<Arc<dyn SubchunkVerifier>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Message {
    Push {
        job: u64,
        offer: (u64, u64, u64),
        reply_to: String,
        session: String,
        budget_us: u64,
        items: Vec<PushItem>,
    },
    Cancel {
        job: u64,
        reply_to: String,
    },
    CancelEpoch {
        job: u64,
        reply_to: String,
        incarnation: u64,
    },
    Done {
        job: u64,
        ok: bool,
    },
    Cancelled {
        job: u64,
    },
    Unknown {
        job: u64,
    },
}

impl Message {
    fn frames(&self) -> Vec<Bytes> {
        let mut out = Writer::new();
        let kind = match self {
            Message::Push {
                job,
                offer,
                reply_to,
                session,
                budget_us,
                items,
            } => {
                out.u64(*job);
                out.u64(offer.0);
                out.u64(offer.1);
                out.u64(offer.2);
                out.bytes(reply_to.as_bytes());
                out.bytes(session.as_bytes());
                out.u64(*budget_us);
                out.count(items.len());
                for item in items {
                    out.u32(item.group);
                    out.i64(i64::from(item.block));
                    out.u64(item.slot_gen);
                    out.count(item.spans.len());
                    for span in &item.spans {
                        out.u64(span.offset);
                        out.u64(span.address);
                        out.u64(span.length);
                    }
                }
                PUSH_V3
            }
            Message::Cancel { job, reply_to } => {
                out.u64(*job);
                out.bytes(reply_to.as_bytes());
                CANCEL
            }
            Message::CancelEpoch {
                job,
                reply_to,
                incarnation,
            } => {
                out.u64(*job);
                out.bytes(reply_to.as_bytes());
                out.u64(*incarnation);
                CANCEL_EPOCH
            }
            Message::Done { job, ok } => {
                out.u64(*job);
                out.flag(*ok);
                DONE
            }
            Message::Cancelled { job } => {
                out.u64(*job);
                CANCELLED
            }
            Message::Unknown { job } => {
                out.u64(*job);
                UNKNOWN
            }
        };
        vec![Bytes::from_static(kind), Bytes::from(out.finish())]
    }

    fn parse(frames: &[Bytes]) -> Result<Self, PushError> {
        if frames
            .first()
            .is_some_and(|kind| kind.as_ref() == LEGACY_PUSH)
        {
            return Err(PushError::LegacyUnauthenticatedPushRejected);
        }
        Self::decode(frames).ok_or(PushError::Malformed)
    }

    fn decode(frames: &[Bytes]) -> Option<Self> {
        let [kind, payload] = frames else {
            return None;
        };
        // Even a maximum-size window uses less than 256 KiB.
        if payload.len() > 256 * 1024 {
            return None;
        }
        let mut reader = Reader::new(payload);
        let text = |reader: &mut Reader<'_>| {
            let bytes = reader.bytes()?;
            if bytes.is_empty() || bytes.len() > 1024 {
                return None;
            }
            String::from_utf8(bytes.to_vec()).ok()
        };
        let message = match kind.as_ref() {
            PUSH_V3 => {
                let job = reader.u64()?;
                let offer = (reader.u64()?, reader.u64()?, reader.u64()?);
                let reply_to = text(&mut reader)?;
                let session = text(&mut reader)?;
                let budget_us = reader.u64()?;
                let count = reader.count()?;
                if count == 0
                    || count > MAX_WINDOW_ROWS
                    || offer.0 == 0
                    || offer.1 == 0
                    || offer.2 == 0
                {
                    return None;
                }
                let mut rows_left = MAX_WINDOW_ROWS;
                let mut items = Vec::new();
                for _ in 0..count {
                    let group = reader.u32()?;
                    let block = i32::try_from(reader.i64()?).ok()?;
                    let slot_gen = reader.u64()?;
                    let spans_count = reader.count()?;
                    if spans_count == 0 || slot_gen == 0 {
                        return None;
                    }
                    rows_left = rows_left.checked_sub(spans_count)?;
                    let mut spans = Vec::new();
                    for _ in 0..spans_count {
                        spans.push(PushSpan {
                            offset: reader.u64()?,
                            address: reader.u64()?,
                            length: reader.u64()?,
                        });
                    }
                    items.push(PushItem {
                        group,
                        block,
                        slot_gen,
                        spans,
                    });
                }
                requested_bytes(&items).ok()?;
                Message::Push {
                    job,
                    offer,
                    reply_to,
                    session,
                    budget_us,
                    items,
                }
            }
            CANCEL => Message::Cancel {
                job: reader.u64()?,
                reply_to: text(&mut reader)?,
            },
            CANCEL_EPOCH => Message::CancelEpoch {
                job: reader.u64()?,
                reply_to: text(&mut reader)?,
                incarnation: reader.u64()?,
            },
            DONE => Message::Done {
                job: reader.u64()?,
                ok: reader.flag()?,
            },
            CANCELLED => Message::Cancelled { job: reader.u64()? },
            UNKNOWN => Message::Unknown { job: reader.u64()? },
            _ => return None,
        };
        reader.finish(message)
    }
}

/// The ring's free slots.
pub(super) struct Slots {
    total: usize,
    max_per_job: usize,
    bound: Duration,
    pool: Mutex<SlotPool>,
    returned: Condvar,
    #[cfg(test)]
    clock: Option<Arc<Mutex<Instant>>>,
}

struct SlotPool {
    free: Vec<usize>,
    serial: u64,
    progress: u64,
    owners: HashMap<usize, SlotOwner>,
}

struct SlotOwner {
    serial: u64,
    reusable_at: Option<Instant>,
    quarantined: bool,
    awaiting_read_retirement: bool,
    released: bool,
}

impl SlotPool {
    fn reap(&mut self, now: Instant) {
        self.owners.retain(|slot, owner| {
            if owner.released && owner.reusable_at.is_some_and(|end| end <= now) {
                self.free.push(*slot);
                return false;
            }
            true
        });
    }
}

impl Slots {
    pub(super) fn new(
        total: usize,
        max_per_job: usize,
        free: Vec<usize>,
        bound: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            total,
            max_per_job,
            bound,
            pool: Mutex::new(SlotPool {
                free,
                serial: 0,
                progress: 0,
                owners: HashMap::new(),
            }),
            returned: Condvar::new(),
            #[cfg(test)]
            clock: None,
        })
    }

    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(clock) = &self.clock {
            return *clock.lock();
        }
        Instant::now()
    }

    fn has_available_slots(&self) -> bool {
        let mut pool = self.pool.lock();
        pool.reap(self.now());
        pool.owners.values().filter(|o| o.quarantined).count() < self.total
    }

    fn acquire(self: &Arc<Self>, pool: &mut SlotPool) -> Option<SlotGuard> {
        let slot = pool.free.pop()?;
        pool.serial = pool
            .serial
            .checked_add(1)
            .expect("peer slot identity exhausted");
        let serial = pool.serial;
        pool.owners.insert(
            slot,
            SlotOwner {
                serial,
                reusable_at: None,
                quarantined: false,
                awaiting_read_retirement: false,
                released: false,
            },
        );
        Some(SlotGuard {
            slots: self.clone(),
            slot,
            serial,
        })
    }

    #[cfg(test)]
    fn take(self: &Arc<Self>, deadline: Instant, cancelled: &AtomicBool) -> Option<SlotGuard> {
        let mut pool = self.pool.lock();
        loop {
            let now = self.now();
            if cancelled.load(Ordering::Acquire) || now >= deadline {
                return None;
            }
            pool.reap(now);
            if let Some(guard) = self.acquire(&mut pool) {
                return Some(guard);
            }
            let wake = pool
                .owners
                .values()
                .filter(|o| o.released)
                .filter_map(|o| o.reusable_at)
                .min()
                .unwrap_or(deadline);
            self.returned.wait_until(&mut pool, wake.min(deadline));
        }
    }

    pub(super) fn try_take(self: &Arc<Self>) -> Option<SlotGuard> {
        let mut pool = self.pool.lock();
        pool.reap(self.now());
        self.acquire(&mut pool)
    }

    pub(super) fn free_count(&self) -> usize {
        let mut pool = self.pool.lock();
        pool.reap(self.now());
        pool.free.len()
    }

    fn pending_retirement(&self, now: Instant) -> (Option<Instant>, bool) {
        let mut pool = self.pool.lock();
        pool.reap(now);
        let latest = pool.owners.values().filter_map(|o| o.reusable_at).max();
        let permanent = pool
            .owners
            .values()
            .any(|o| o.reusable_at.is_none() && o.quarantined && !o.awaiting_read_retirement);
        (latest, permanent)
    }

    fn mark_inflight_reads_quarantined(&self) {
        let mut pool = self.pool.lock();
        for owner in pool.owners.values_mut() {
            if !owner.quarantined {
                owner.reusable_at = None;
                owner.quarantined = true;
                owner.awaiting_read_retirement = true;
            }
        }
    }

    fn progress(&self) -> u64 {
        self.pool.lock().progress
    }

    fn wait_for_progress(&self, observed: u64, timeout: Duration) {
        let mut pool = self.pool.lock();
        if pool.progress == observed {
            self.returned.wait_for(&mut pool, timeout);
        }
    }

    pub(super) fn wake_all(&self) {
        self.notify(&mut self.pool.lock());
    }

    fn notify(&self, pool: &mut SlotPool) {
        pool.progress = pool.progress.wrapping_add(1);
        self.returned.notify_all();
    }
}

/// CPU manipulation has exclusive ownership. Only a submitted I/O (or an
/// uncertain return) arms timed reuse. A late callback cannot free a new owner.
pub(super) struct SlotGuard {
    slots: Arc<Slots>,
    slot: usize,
    serial: u64,
}

impl SlotGuard {
    pub(super) fn pool(&self) -> Arc<Slots> {
        self.slots.clone()
    }

    pub(super) fn index(&self) -> usize {
        self.slot
    }

    #[cfg(test)]
    fn set_cutoff(&self, cutoff: Option<Instant>) -> bool {
        let mut pool = self.slots.pool.lock();
        let Some(owner) = pool
            .owners
            .get_mut(&self.slot)
            .filter(|o| o.serial == self.serial)
        else {
            return false;
        };
        owner.reusable_at = cutoff.and_then(|t| t.checked_add(self.slots.bound));
        owner.released = cutoff.is_some();
        self.slots.notify(&mut pool);
        true
    }

    pub(super) fn fence(&self) {
        let now = self.slots.now();
        let mut pool = self.slots.pool.lock();
        if let Some(o) = pool.owners.get_mut(&self.slot).filter(|o| {
            o.serial == self.serial
                && (!o.quarantined || o.reusable_at.is_some() || o.awaiting_read_retirement)
        }) {
            let until = now + self.slots.bound;
            o.reusable_at = Some(o.reusable_at.map_or(until, |old| old.max(until)));
            o.quarantined = true;
            o.awaiting_read_retirement = false;
            self.slots.notify(&mut pool);
        }
    }

    pub(super) fn quarantine_permanent(&self) {
        let mut pool = self.slots.pool.lock();
        if let Some(o) = pool
            .owners
            .get_mut(&self.slot)
            .filter(|o| o.serial == self.serial)
        {
            o.reusable_at = None;
            o.quarantined = true;
            o.awaiting_read_retirement = false;
            self.slots.notify(&mut pool);
        }
    }

    #[cfg(test)]
    fn quarantine(self) {
        self.fence();
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.fence();
        }
        let now = self.slots.now();
        let mut pool = self.slots.pool.lock();
        if let Some(o) = pool
            .owners
            .get_mut(&self.slot)
            .filter(|o| o.serial == self.serial)
        {
            o.released = true;
            if !o.quarantined || o.awaiting_read_retirement {
                pool.owners.remove(&self.slot);
                pool.free.push(self.slot);
            } else {
                pool.reap(now);
            }
            self.slots.notify(&mut pool);
        }
    }
}

/// Maximum completed or cancelled clean push job keys retained to fence
/// duplicate or late-arriving Push messages after a Cancel.
const MAX_FENCED_JOBS: usize = 16_384;
/// Maximum `UnknownRetirement` job keys stored explicitly; if exceeded, the
/// holder quarantines Disk serving and records per-`(reply_to, incarnation)`
/// high-water marks so overflowed unknown retirements still answer `Unknown`
/// without falsely freezing brand-new jobs from healthy readers.
const MAX_UNKNOWN_FENCED_JOBS: usize = 65_536;
/// Maximum distinct `(reply_to, incarnation)` high-water mark entries tracked
/// after `unknown` overflows before falling back to conservative `Unknown`.
const MAX_UNKNOWN_HWM_PEERS: usize = 4_096;
/// Upper bound on concurrent push worker threads per holder.
pub(crate) const MAX_PUSH_WORKERS: usize = 16;
/// Upper bound on queued pushes waiting for a worker before fast-failing.
/// Sized for 64 concurrent TP8/KVP8 landings (8 reader ranks per holder rank).
const MAX_QUEUED_PUSHES: usize = 512;
/// Cap remote budgets so `Instant::now() + budget` can never overflow.
const MAX_PUSH_BUDGET: Duration = Duration::from_secs(3600);

/// Scopes a push job id to the reader endpoint that generated it so two
/// readers with colliding incarnations never interfere on the same holder.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct JobKey {
    reply_to: String,
    job: u64,
}

/// Set of `(reply_to, job)` keys that may never start again.
///
/// Clean completions/cancellations use a bounded FIFO (`MAX_FENCED_JOBS`) with
/// sequence-tagged queue entries so upgrading a key to `unknown` never shrinks
/// the live clean window or lets a ghost queue entry evict a re-inserted key.
/// `UnknownRetirement` entries are NEVER FIFO-evicted by normal push traffic;
/// if `unknown` reaches `MAX_UNKNOWN_FENCED_JOBS`, Disk serving is quarantined
/// and overflowed unknown keys are bounded per `(reply_to, incarnation)` high-
/// water mark so replays stay `Unknown` while fresh jobs fail cleanly (`Done`).
#[derive(Default)]
struct FencedJobs {
    clean: HashMap<JobKey, u64>,
    order: VecDeque<(JobKey, u64)>,
    unknown: HashSet<JobKey>,
    /// Keys cancelled after `unknown_overflowed` became true whose retirement
    /// may have been unknown: fenced against late `Push`es without ever
    /// entering `clean` (so repeat `Cancel`s stay `Unknown`).
    overflow_cancelled: HashMap<JobKey, u64>,
    overflow_order: VecDeque<(JobKey, u64)>,
    next_seq: u64,
    /// Per `(reply_to, incarnation = (job >> 32) as u32)` maximum `job` id among
    /// unknown retirements that could not fit in `unknown`.
    unknown_hwm: HashMap<String, HashMap<u32, u64>>,
    unknown_hwm_entries: usize,
    /// Reader endpoints that experienced at least one unknown retirement.
    /// Keeps `hwm_overflowed` from sending unrecognized `u` frames in reply to
    /// stray `CANCEL` frames from legacy `p`-only peers or freezing unseen
    /// peers that have no unknown-retirement history here.
    v2_peers: HashSet<String>,
    /// Fails closed if `v2_peers` itself reaches capacity under double overflow.
    v2_peers_overflowed: bool,
    unknown_overflowed: bool,
    hwm_overflowed: bool,
}

impl FencedJobs {
    fn contains(&self, key: &JobKey) -> bool {
        self.unknown.contains(key)
            || self.clean.contains_key(key)
            || self.overflow_cancelled.contains_key(key)
    }

    fn is_unknown_overflowed(&self) -> bool {
        self.unknown_overflowed
    }

    fn note_v2_peer(&mut self, reply_to: &str) {
        if !self.v2_peers.contains(reply_to) {
            if self.v2_peers.len() < MAX_UNKNOWN_FENCED_JOBS {
                self.v2_peers.insert(reply_to.to_owned());
            } else {
                self.v2_peers_overflowed = true;
            }
        }
    }

    /// Whether `key` is known or conservatively suspected to have retired with
    /// unknown RDMA write state.
    fn may_be_unknown(&self, key: &JobKey) -> bool {
        if self.unknown.contains(key) {
            return true;
        }
        if !self.unknown_overflowed || self.clean.contains_key(key) {
            return false;
        }
        let incarnation = (key.job >> 32) as u32;
        if self
            .unknown_hwm
            .get(key.reply_to.as_str())
            .and_then(|incarnations| incarnations.get(&incarnation))
            .is_some_and(|&max_job| key.job <= max_job)
        {
            return true;
        }
        self.hwm_overflowed
            && (self.v2_peers_overflowed || self.v2_peers.contains(key.reply_to.as_str()))
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    fn record_unknown_overflow(&mut self, key: JobKey) {
        self.note_v2_peer(&key.reply_to);
        if !self.unknown_overflowed {
            self.unknown_overflowed = true;
            tracing::error!(
                unknown_fenced = self.unknown.len(),
                job = key.job,
                reader = %key.reply_to,
                "peer push unknown-retirement fence capacity reached; quarantining holder Disk pushes"
            );
        }
        let incarnation = (key.job >> 32) as u32;
        if let Some(incarnations) = self.unknown_hwm.get_mut(key.reply_to.as_str()) {
            if let Some(max_job) = incarnations.get_mut(&incarnation) {
                *max_job = (*max_job).max(key.job);
                return;
            }
            if self.unknown_hwm_entries < MAX_UNKNOWN_HWM_PEERS {
                incarnations.insert(incarnation, key.job);
                self.unknown_hwm_entries += 1;
            } else {
                self.hwm_overflowed = true;
            }
            return;
        }
        if self.unknown_hwm_entries < MAX_UNKNOWN_HWM_PEERS {
            let mut incarnations = HashMap::new();
            incarnations.insert(incarnation, key.job);
            self.unknown_hwm.insert(key.reply_to, incarnations);
            self.unknown_hwm_entries += 1;
        } else {
            self.hwm_overflowed = true;
        }
    }

    fn insert_overflow_cancelled(&mut self, key: JobKey) {
        if self.unknown.contains(&key)
            || self.clean.contains_key(&key)
            || self.overflow_cancelled.contains_key(&key)
        {
            return;
        }
        let seq = self.alloc_seq();
        self.overflow_cancelled.insert(key.clone(), seq);
        self.overflow_order.push_back((key, seq));
        while self.overflow_cancelled.len() > MAX_FENCED_JOBS {
            let Some((oldest, oldest_seq)) = self.overflow_order.pop_front() else {
                break;
            };
            if self.overflow_cancelled.get(&oldest) == Some(&oldest_seq) {
                self.overflow_cancelled.remove(&oldest);
            }
        }
        if self.overflow_order.len() > MAX_FENCED_JOBS * 2 {
            self.overflow_order
                .retain(|(k, s)| self.overflow_cancelled.get(k) == Some(s));
        }
    }

    fn insert(&mut self, key: JobKey, unknown: bool) {
        if unknown {
            self.note_v2_peer(&key.reply_to);
            self.clean.remove(&key);
            self.overflow_cancelled.remove(&key);
            if self.unknown.contains(&key) {
                return;
            }
            if self.unknown.len() < MAX_UNKNOWN_FENCED_JOBS {
                self.unknown.insert(key);
            } else {
                self.record_unknown_overflow(key);
            }
            return;
        }
        if self.unknown.contains(&key) || self.clean.contains_key(&key) {
            return;
        }
        self.overflow_cancelled.remove(&key);
        let seq = self.alloc_seq();
        self.clean.insert(key.clone(), seq);
        self.order.push_back((key, seq));
        while self.clean.len() > MAX_FENCED_JOBS {
            let Some((oldest, oldest_seq)) = self.order.pop_front() else {
                break;
            };
            if self.clean.get(&oldest) == Some(&oldest_seq) {
                self.clean.remove(&oldest);
            }
        }
        if self.order.len() > MAX_FENCED_JOBS * 2 {
            self.order.retain(|(k, s)| self.clean.get(k) == Some(s));
        }
    }
}

/// Validates that every span has positive length, stays within the block's
/// byte range, and does not wrap the destination address space.
fn validate_spans(spans: &[PushSpan], block_bytes: u64) -> bool {
    spans.iter().all(|span| {
        span.length > 0
            && span
                .offset
                .checked_add(span.length)
                .is_some_and(|end| end <= block_bytes)
            && span.address.checked_add(span.length).is_some()
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunOutcome {
    Landed,
    RetiredFailed,
    UnknownRetirement,
}

enum CancelAck {
    Pending(Option<String>),
    WritesRetired { unknown: bool },
}

/// A push the holder runs, and whether the reader cancelled it.
struct Running {
    offer: Option<(u64, u64, u64)>,
    revoked_at: std::sync::OnceLock<Instant>,
    cancelled: Arc<AtomicBool>,
    /// State machine preventing lost `Cancelled`/`Unknown` ACKs when Cancel races
    /// write retirement.
    ack: Mutex<CancelAck>,
}

impl Running {
    fn new(offer: Option<(u64, u64, u64)>) -> Self {
        Self {
            offer,
            revoked_at: Default::default(),
            cancelled: Default::default(),
            ack: Mutex::new(CancelAck::Pending(None)),
        }
    }

    /// Marks the job cancelled; returns `Some((reply_to, unknown))` if all RDMA
    /// writes have already retired (including while Disk reads are still
    /// draining) so the caller must answer immediately.
    fn cancel(&self, reply_to: String) -> Option<(String, bool)> {
        self.cancelled.store(true, Ordering::Release);
        let mut ack = self.ack.lock();
        match &mut *ack {
            CancelAck::Pending(slot) => {
                *slot = Some(reply_to);
                None
            }
            CancelAck::WritesRetired { unknown } => Some((reply_to, *unknown)),
        }
    }

    /// Transitions to `WritesRetired` and returns any pending cancellation
    /// target. The job may still stay registered in `HolderState.running` until
    /// in-flight Disk reads drain.
    fn retire_writes(&self, unknown: bool) -> Option<String> {
        let mut ack = self.ack.lock();
        match std::mem::replace(&mut *ack, CancelAck::WritesRetired { unknown }) {
            CancelAck::Pending(reply_to) => reply_to,
            CancelAck::WritesRetired { .. } => None,
        }
    }
}

struct QueuedPush {
    guard: JobGuard,
    deadline: Instant,
    session: String,
    items: Vec<PushItem>,
}

/// Owns a push job's registration in `HolderState.running`. Dropping it removes
/// the job from `running`, fences the key, and sends `Done`/`Unknown` (plus any
/// pending `Cancelled`/`Unknown`) if `retire_writes()` has not already sent
/// them before in-flight Disk reads finished draining.
struct JobGuard {
    state: Arc<HolderState>,
    sockets: Weak<Sockets>,
    key: JobKey,
    running: Arc<Running>,
    outcome: RunOutcome,
    replied: AtomicBool,
}

impl JobGuard {
    /// Send the terminal push reply (`Done { ok: false }` or `Unknown`) and
    /// acknowledge pending/future `Cancel` requests as soon as a stopped job's
    /// RDMA writes have retired, while keeping this guard in
    /// `HolderState.running` until in-flight Disk reads drain so
    /// `cancel_offer()` still protects source Disk pins.
    fn retire_writes(&self, unknown: bool) {
        if !self.replied.swap(true, Ordering::AcqRel) {
            if let Some(sockets) = self.sockets.upgrade() {
                let reply = if unknown {
                    Message::Unknown { job: self.key.job }
                } else {
                    Message::Done {
                        job: self.key.job,
                        ok: false,
                    }
                };
                send(&sockets, &self.key.reply_to, &reply);
            }
        }
        self.ack_cancel(unknown);
    }

    fn ack_cancel(&self, unknown: bool) {
        if let Some(acknowledge) = self.running.retire_writes(unknown) {
            if let Some(sockets) = self.sockets.upgrade() {
                let cancel_reply = if unknown {
                    Message::Unknown { job: self.key.job }
                } else {
                    Message::Cancelled { job: self.key.job }
                };
                send(&sockets, &acknowledge, &cancel_reply);
            }
        }
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        let unknown = matches!(self.outcome, RunOutcome::UnknownRetirement);
        {
            let mut running_map = self.state.running.lock();
            running_map.remove(&self.key);
            self.state.fenced.lock().insert(self.key.clone(), unknown);
        }
        if !self.replied.swap(true, Ordering::AcqRel) {
            if let Some(sockets) = self.sockets.upgrade() {
                let reply = match self.outcome {
                    RunOutcome::Landed => Message::Done {
                        job: self.key.job,
                        ok: true,
                    },
                    RunOutcome::RetiredFailed => Message::Done {
                        job: self.key.job,
                        ok: false,
                    },
                    RunOutcome::UnknownRetirement => Message::Unknown { job: self.key.job },
                };
                send(&sockets, &self.key.reply_to, &reply);
            }
        }
        self.ack_cancel(unknown);
    }
}

#[cfg(test)]
pub(super) struct ReadCompletionGate {
    pub registered: mpsc::Sender<()>,
    pub entered_callback: mpsc::Sender<()>,
    pub resume: Mutex<mpsc::Receiver<()>>,
}

/// Shared holder state accessed by worker threads and the dispatcher.
struct HolderState {
    // Join the WRITE workers before releasing the source and its ring.
    writes: Mutex<Option<Writes>>,
    slots: Arc<Slots>,
    chunks: ChunkCache,
    pack_slots: Arc<Slots>,
    running: Mutex<HashMap<JobKey, Arc<Running>>>,
    fenced: Mutex<FencedJobs>,
    /// Active `(incarnation, epoch, offer_id)` authorizations and per-slot
    /// authorization reference counts for `O(revoked_slots)` invalidation.
    active_offers: Mutex<ActiveOffers>,
    incarnation: AtomicU64,
    offer_accept_window: Duration,
    offer_push_deadline: Duration,
    shutting_down: AtomicBool,
    // Keep `source` last so `writes` and `chunks` drop before `source.writer`,
    // and `source.writer` drops before `source.ring`.
    source: PushSource,
}

#[derive(Default)]
struct ActiveOffers {
    offers: HashMap<(u64, u64, u64), ActiveOffer>,
    slot_refs: HashMap<(u64, u64, u32, i32, u64), usize>,
}

struct ActiveOffer {
    since: Instant,
    extension: Duration,
    disk_slots: Arc<HashMap<(u32, i32), u64>>,
}

impl ActiveOffer {
    fn authorizes(&self, items: &[PushItem]) -> bool {
        items.iter().all(|item| {
            self.disk_slots
                .get(&(item.group, item.block))
                .is_some_and(|&generation| generation == item.slot_gen)
        })
    }
}

/// Bounded FIFO push queue supporting O(Q) removal of cancelled queued items
/// without head-of-line blocking behind long-running worker jobs.
struct PushQueueInner {
    items: VecDeque<QueuedPush>,
    closed: bool,
}

struct PushQueue {
    inner: Mutex<PushQueueInner>,
    available: Condvar,
}

impl PushQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(PushQueueInner {
                items: VecDeque::new(),
                closed: false,
            }),
            available: Condvar::new(),
        }
    }

    fn try_push(&self, item: QueuedPush) -> Option<(QueuedPush, bool)> {
        let mut inner = self.inner.lock();
        if inner.closed {
            return Some((item, true));
        }
        if inner.items.len() >= MAX_QUEUED_PUSHES {
            return Some((item, false));
        }
        inner.items.push_back(item);
        self.available.notify_one();
        None
    }

    fn pop(&self) -> Option<QueuedPush> {
        let mut inner = self.inner.lock();
        loop {
            if let Some(item) = inner.items.pop_front() {
                return Some(item);
            }
            if inner.closed {
                return None;
            }
            self.available.wait(&mut inner);
        }
    }

    /// Removes and returns all queued pushes matching `pred` so the caller can
    /// drop their `JobGuard`s outside the queue lock.
    fn drain_matching(&self, mut pred: impl FnMut(&QueuedPush) -> bool) -> Vec<QueuedPush> {
        let mut inner = self.inner.lock();
        let mut removed = Vec::new();
        let mut i = 0;
        while i < inner.items.len() {
            if pred(&inner.items[i]) {
                if let Some(item) = inner.items.remove(i) {
                    removed.push(item);
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    fn close(&self) -> Vec<QueuedPush> {
        let mut inner = self.inner.lock();
        inner.closed = true;
        let remaining: Vec<_> = inner.items.drain(..).collect();
        self.available.notify_all();
        remaining
    }
}

/// The holder's half: a bounded worker pool serving Disk pushes.
struct Holder {
    state: Arc<HolderState>,
    queue: Arc<PushQueue>,
    workers: Mutex<Vec<thread::JoinHandle<()>>>,
    exited: Mutex<mpsc::Receiver<()>>,
}

impl Holder {
    #[cfg(test)]
    fn new(source: PushSource) -> Result<Self, String> {
        Self::new_with_offer_windows(source, OFFER_PUSH_ACCEPT_WINDOW, OFFER_PUSH_DEADLINE, None)
    }

    #[cfg(test)]
    fn new_with_offer_windows(
        source: PushSource,
        offer_accept_window: Duration,
        offer_push_deadline: Duration,
        read_completion_gate: Option<Arc<ReadCompletionGate>>,
    ) -> Result<Self, String> {
        Self::with_bound_and_gate(
            source,
            offer_accept_window,
            offer_push_deadline,
            Duration::from_millis(super::DEFAULT_RETIREMENT_BOUND_MS.into()),
            read_completion_gate,
        )
    }

    fn with_bound(
        source: PushSource,
        offer_accept_window: Duration,
        offer_push_deadline: Duration,
        bound: Duration,
    ) -> Result<Self, String> {
        Self::with_bound_and_gate(
            source,
            offer_accept_window,
            offer_push_deadline,
            bound,
            #[cfg(test)]
            None,
        )
    }

    fn with_bound_and_gate(
        source: PushSource,
        offer_accept_window: Duration,
        offer_push_deadline: Duration,
        bound: Duration,
        #[cfg(test)] read_completion_gate: Option<Arc<ReadCompletionGate>>,
    ) -> Result<Self, String> {
        if bound.is_zero() {
            return Err("peer DMA retirement bound must be positive".into());
        }

        let total_slots = source.ring.size() / source.slot_bytes.max(1);
        let Some(slots) = total_slots.checked_sub(source.pack_slots) else {
            return Err("invalid peer ring packing reservation".to_owned());
        };
        if slots == 0 || source.slot_bytes % ts_disk::ALIGNMENT != 0 {
            return Err("the staging ring holds no aligned slot".to_owned());
        }
        if source
            .disk_layout
            .groups
            .iter()
            .any(|group| group.block_bytes.min(PUSH_SUBCHUNK_BYTES) > source.slot_bytes)
            || source.read_ahead == 0
        {
            return Err("invalid peer sub-chunk ring geometry or read-ahead depth".to_owned());
        }
        let read_ahead = source.read_ahead.min(slots);
        let pack_slots = Slots::new(source.pack_slots, 0, (slots..total_slots).collect(), bound);
        #[allow(unused_mut)]
        let mut chunks = ChunkCache::default();
        #[cfg(test)]
        {
            chunks.read_completion_gate = read_completion_gate;
        }
        let state = Arc::new(HolderState {
            writes: Mutex::new(Some(
                Writes::start(slots.clamp(1, MAX_PUSH_WORKERS))
                    .map_err(|error| format!("starting peer WRITE workers: {error}"))?,
            )),
            slots: Slots::new(slots, read_ahead, (0..slots).collect(), bound),
            chunks,
            pack_slots,
            running: Mutex::new(HashMap::new()),
            fenced: Mutex::new(FencedJobs::default()),
            active_offers: Mutex::new(ActiveOffers::default()),
            incarnation: AtomicU64::new(0),
            offer_accept_window,
            offer_push_deadline,
            shutting_down: AtomicBool::new(false),
            source,
        });
        let worker_count = slots.clamp(1, MAX_PUSH_WORKERS);
        let queue = Arc::new(PushQueue::new());
        // Own spawned workers under a startup guard so a later spawn failure
        // closes the queue and joins already-started workers before releasing
        // `HolderState` (WRITE pool, staging ring, native registrations).
        struct StartupGuard {
            queue: Arc<PushQueue>,
            workers: Vec<thread::JoinHandle<()>>,
        }
        impl Drop for StartupGuard {
            fn drop(&mut self) {
                if !self.workers.is_empty() {
                    let _ = self.queue.close();
                    for worker in self.workers.drain(..) {
                        let _ = worker.join();
                    }
                }
            }
        }
        let mut guard = StartupGuard {
            queue: queue.clone(),
            workers: Vec::with_capacity(worker_count),
        };
        let (exit, exited) = mpsc::channel();
        for index in 0..worker_count {
            let (state, queue, exit) = (state.clone(), queue.clone(), exit.clone());
            let worker = thread::Builder::new()
                .name(format!("ts-peer-push-job-{index}"))
                .spawn(move || {
                    struct ExitNotice(mpsc::Sender<()>);
                    impl Drop for ExitNotice {
                        fn drop(&mut self) {
                            let _ = self.0.send(());
                        }
                    }
                    let _exit = ExitNotice(exit);
                    loop {
                        let Some(mut queued) = queue.pop() else {
                            return;
                        };
                        let started = Instant::now();
                        let deadline = queued.deadline;
                        // Isolate a per-job panic so a fixed-size worker pool is never
                        // permanently drained by an unexpected fault in a single push
                        // (e.g. an external writer/FFI panic). During unwind, `SlotGuard`
                        // quarantines potentially active slots until the access bound,
                        // while `JobGuard` reports unknown retirement to the reader.
                        let outcome =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                state.run(
                                    &queued.session,
                                    deadline,
                                    &queued.items,
                                    &queued.guard.running,
                                    Some(&queued.guard),
                                )
                            })) {
                                Ok(outcome) => outcome,
                                Err(_) => {
                                    tracing::error!(
                                        job = queued.guard.key.job,
                                        worker = index,
                                        free_slots = state.slots.free_count(),
                                        "peer push worker caught panic; failing job without retiring worker"
                                    );
                                    RunOutcome::UnknownRetirement
                                }
                            };
                        queued.guard.outcome = outcome;
                        tracing::debug!(
                            job = queued.guard.key.job,
                            blocks = queued.items.len(),
                            ?outcome,
                            elapsed_us = started.elapsed().as_micros() as u64,
                            "peer push ended"
                        );
                    }
                })
                .map_err(|error| format!("starting peer push worker: {error}"))?;
            guard.workers.push(worker);
        }
        let workers = std::mem::take(&mut guard.workers);
        Ok(Self {
            state,
            queue,
            workers: Mutex::new(workers),
            exited: Mutex::new(exited),
        })
    }

    fn enqueue(
        &self,
        sockets: Weak<Sockets>,
        key: JobKey,
        offer: (u64, u64, u64),
        session: String,
        budget: Duration,
        items: Vec<PushItem>,
    ) {
        let arrived = Instant::now();
        let current_inc = self.state.incarnation.load(Ordering::Acquire);
        if current_inc != 0 && offer.0 != current_inc {
            if let Some(sockets) = sockets.upgrade() {
                send(&sockets, &key.reply_to, &Message::Unknown { job: key.job });
            }
            return;
        }
        let running = Arc::new(Running::new(Some(offer)));
        enum Reject {
            InFlightDuplicate,
            FencedUnknown,
            Quarantined,
            Unavailable,
            Clean,
        }
        let mut offer_deadline: Option<Instant> = None;
        let reject = {
            let mut running_map = self.state.running.lock();
            if running_map.contains_key(&key) {
                Some(Reject::InFlightDuplicate)
            } else {
                let mut fenced = self.state.fenced.lock();
                if fenced.may_be_unknown(&key) {
                    Some(Reject::FencedUnknown)
                } else if self.state.shutting_down.load(Ordering::Acquire)
                    || self.state.source.executor.degraded()
                {
                    fenced.insert(key.clone(), false);
                    Some(Reject::Unavailable)
                } else if fenced.is_unknown_overflowed()
                    || !self.state.slots.has_available_slots()
                    || !self.state.has_progressing_write_worker()
                {
                    // Holder Disk serving is quarantined (unknown-fence overflow or
                    // all staging slots quarantined by unretired RDMA writes), and
                    // `key` is provably not an earlier unknown job: record it in
                    // `clean` and reject cleanly (`Done`) so healthy readers never
                    // freeze destination memory.
                    fenced.insert(key.clone(), false);
                    Some(Reject::Quarantined)
                } else {
                    let offer_unauthorized = {
                        let active = self.state.active_offers.lock();
                        match active.offers.get(&offer) {
                            Some(active)
                                if arrived.saturating_duration_since(active.since)
                                    < self.state.offer_accept_window + active.extension
                                    && active.authorizes(&items) =>
                            {
                                offer_deadline = Some(
                                    active.since
                                        + self.state.offer_push_deadline
                                        + active.extension,
                                );
                                false
                            }
                            _ => true,
                        }
                    };
                    if offer_unauthorized || fenced.contains(&key) {
                        Some(Reject::Clean)
                    } else {
                        running_map.insert(key.clone(), running.clone());
                        None
                    }
                }
            }
        };
        if let Some(reason) = reject {
            match reason {
                Reject::InFlightDuplicate => {
                    // Never send `Done { ok: false }` for an active job: the
                    // reader would treat it as cleanly retired and could reuse
                    // destination memory while the worker is still writing.
                    tracing::warn!(
                        job = key.job,
                        ?offer,
                        reader = key.reply_to,
                        "dropping duplicate peer push for in-flight job"
                    );
                }
                Reject::FencedUnknown => {
                    tracing::warn!(
                        job = key.job,
                        ?offer,
                        reader = key.reply_to,
                        "rejecting peer push for job with unknown retirement"
                    );
                    if let Some(sockets) = sockets.upgrade() {
                        send(&sockets, &key.reply_to, &Message::Unknown { job: key.job });
                    }
                }
                Reject::Quarantined | Reject::Unavailable => {
                    let reason = match reason {
                        Reject::Unavailable => {
                            "Disk serving is closing or its executor is degraded"
                        }
                        _ => "Disk serving is quarantined",
                    };
                    tracing::warn!(
                        job = key.job,
                        ?offer,
                        reader = key.reply_to,
                        reason,
                        "rejecting peer push with retired status"
                    );
                    if let Some(sockets) = sockets.upgrade() {
                        send(
                            &sockets,
                            &key.reply_to,
                            &Message::Done {
                                job: key.job,
                                ok: false,
                            },
                        );
                    }
                }
                Reject::Clean => {
                    tracing::warn!(
                        job = key.job,
                        ?offer,
                        reader = key.reply_to,
                        "rejecting fenced or unauthorized-offer peer push"
                    );
                    if let Some(sockets) = sockets.upgrade() {
                        send(
                            &sockets,
                            &key.reply_to,
                            &Message::Done {
                                job: key.job,
                                ok: false,
                            },
                        );
                    }
                }
            }
            return;
        }
        let guard = JobGuard {
            state: self.state.clone(),
            sockets,
            key,
            running,
            outcome: RunOutcome::RetiredFailed,
            replied: AtomicBool::new(false),
        };
        let mut deadline = arrived + budget.min(MAX_PUSH_BUDGET);
        if let Some(cap) = offer_deadline {
            deadline = deadline.min(cap);
        }
        let queued = QueuedPush {
            guard,
            deadline,
            session,
            items,
        };
        // Drop any rejected `QueuedPush` (and its `JobGuard`) AFTER releasing
        // the queue lock to avoid nested lock acquisition under `queue.inner`.
        if let Some((rejected, closed)) = self.queue.try_push(queued) {
            if closed {
                tracing::warn!("peer push queue closed; rejecting");
            } else {
                tracing::warn!("peer push queue full; rejecting");
            }
            drop(rejected);
        }
    }

    fn cancel(&self, sockets: &Sockets, key: JobKey) {
        let mut fenced_unknown = false;
        let running = {
            let running_map = self.state.running.lock();
            if let Some(active) = running_map.get(&key) {
                Some(active.clone())
            } else {
                let mut fenced = self.state.fenced.lock();
                fenced_unknown = fenced.may_be_unknown(&key);
                if !fenced.contains(&key) {
                    if fenced_unknown {
                        fenced.insert_overflow_cancelled(key.clone());
                    } else {
                        fenced.insert(key.clone(), false);
                    }
                }
                None
            }
        };
        match running {
            Some(running) => {
                let immediate = running.cancel(key.reply_to.clone());
                // Evict any still-queued copy immediately so it replies
                // `Cancelled` without waiting behind preceding NVMe jobs.
                let evicted = self.queue.drain_matching(|q| q.guard.key == key);
                drop(evicted);
                self.state.slots.wake_all();
                if let Some((reply_to, unknown)) = immediate {
                    let msg = if unknown {
                        Message::Unknown { job: key.job }
                    } else {
                        Message::Cancelled { job: key.job }
                    };
                    send(sockets, &reply_to, &msg);
                }
            }
            None => {
                let msg = if fenced_unknown {
                    Message::Unknown { job: key.job }
                } else {
                    Message::Cancelled { job: key.job }
                };
                send(sockets, &key.reply_to, &msg);
            }
        }
    }

    fn can_serve_disk(&self) -> bool {
        self.state.chunks.evict_uncertain();
        !self.state.shutting_down.load(Ordering::Acquire)
            && !self.state.source.executor.degraded()
            && !self.state.fenced.lock().is_unknown_overflowed()
            && self.state.slots.has_available_slots()
            && self.state.has_progressing_write_worker()
    }

    /// Authorizes `(incarnation, epoch, offer_id)` to serve Disk pushes once pinned.
    fn activate_offer(&self, incarnation: u64, epoch: u64, offer_id: u64, pages: &[PeerPageView]) {
        self.activate_offer_with_extension(incarnation, epoch, offer_id, pages, Duration::ZERO);
    }

    fn activate_offer_with_extension(
        &self,
        incarnation: u64,
        epoch: u64,
        offer_id: u64,
        pages: &[PeerPageView],
        extension: Duration,
    ) {
        if incarnation == 0 || epoch == 0 || offer_id == 0 {
            return;
        }
        self.state.incarnation.store(incarnation, Ordering::Release);
        let mut active = self.state.active_offers.lock();
        let ActiveOffers { offers, slot_refs } = &mut *active;
        if let std::collections::hash_map::Entry::Vacant(entry) =
            offers.entry((incarnation, epoch, offer_id))
        {
            let disk_slots: HashMap<(u32, i32), u64> = pages
                .iter()
                .filter(|page| page.tier == PeerTier::Disk && page.slot_gen != 0)
                .map(|page| ((page.group_id, page.block_id), page.slot_gen))
                .collect();
            for (&(group_id, block_id), &slot_gen) in &disk_slots {
                *slot_refs
                    .entry((incarnation, epoch, group_id, block_id, slot_gen))
                    .or_insert(0) += 1;
            }
            entry.insert(ActiveOffer {
                since: Instant::now(),
                extension,
                disk_slots: Arc::new(disk_slots),
            });
        }
    }

    /// Revokes authorization for `(incarnation, epoch, offer_id)`, evicts still-queued
    /// pushes immediately, and signals active workers tagged with it to stop.
    /// Subsequent polls use the original revocation time. A native caller
    /// which outlives the access bound can no longer hold the offer's file pin.
    fn cancel_offer(&self, incarnation: u64, epoch: u64, offer_id: u64) -> bool {
        if offer_id == 0 {
            return true;
        }
        let pair = (incarnation, epoch, offer_id);
        let invalidated = {
            let running_map = self.state.running.lock();
            let mut active = self.state.active_offers.lock();
            let mut invalidated = HashMap::new();
            if let Some(revoked) = active.offers.remove(&pair) {
                for (&(group_id, block_id), &slot_gen) in revoked.disk_slots.iter() {
                    let key = (incarnation, epoch, group_id, block_id, slot_gen);
                    if let std::collections::hash_map::Entry::Occupied(mut entry) =
                        active.slot_refs.entry(key)
                    {
                        *entry.get_mut() -= 1;
                        if *entry.get() == 0 {
                            entry.remove();
                            invalidated.insert((group_id, block_id), slot_gen);
                        }
                    }
                }
            }
            for running in running_map.values() {
                if running.offer == Some(pair) {
                    running.cancelled.store(true, Ordering::Release);
                    running.revoked_at.get_or_init(Instant::now);
                }
            }
            invalidated
        };
        if !invalidated.is_empty() {
            self.state
                .chunks
                .invalidate_slots(incarnation, epoch, &invalidated);
        }
        // Evict queued jobs for this offer outside locks so their `JobGuard`s
        // retire immediately without waiting behind unrelated queued pushes.
        let evicted = self
            .queue
            .drain_matching(|q| q.guard.running.offer == Some(pair));
        drop(evicted);
        self.state.slots.wake_all();
        !self.state.running.lock().values().any(|running| {
            running.offer == Some(pair)
                && running
                    .revoked_at
                    .get()
                    .is_none_or(|t| t.elapsed() < self.state.slots.bound)
        })
    }

    #[cfg(test)]
    fn shutdown(&self) {
        self.shutdown_with_budget(ts_disk::CLOSE_TIMEOUT);
    }

    fn shutdown_with_budget(&self, budget: Duration) {
        let mut workers = self.workers.lock();
        if self.state.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let deadline = Instant::now() + budget;
        let remaining = self.queue.close();
        {
            let running_map = self.state.running.lock();
            for running in running_map.values() {
                running.cancelled.store(true, Ordering::Release);
            }
        }
        drop(remaining);
        self.state.slots.wake_all();
        self.state.chunks.clear();
        let join_deadline = deadline + SEAL_POLL_INTERVAL;
        let exited = self.exited.lock();
        for _ in 0..workers.len() {
            if exited
                .recv_timeout(join_deadline.saturating_duration_since(Instant::now()))
                .is_err()
            {
                self.state.source.writer.quarantine();
                std::mem::forget(self.state.clone());
                tracing::error!(
                    "peer push shutdown timed out waiting for workers; retaining the staging ring"
                );
                workers.clear();
                return;
            }
        }
        for worker in workers.drain(..) {
            let _ = worker.join();
        }
        let writes_joined = self
            .state
            .writes
            .lock()
            .take()
            .is_none_or(|mut writes| writes.shutdown(join_deadline));
        self.state.chunks.clear();
        if !writes_joined {
            self.state.source.writer.quarantine();
            std::mem::forget(self.state.clone());
            tracing::error!(
                "peer push shutdown timed out waiting for WRITE workers; retaining the staging ring"
            );
            return;
        }
        self.state.slots.mark_inflight_reads_quarantined();
        let now = self.state.slots.now();
        let (latest_read, perm_read) = self.state.slots.pending_retirement(now);
        let (latest_pack, perm_pack) = self.state.pack_slots.pending_retirement(now);
        if perm_read || perm_pack {
            self.state.source.writer.quarantine();
            std::mem::forget(self.state.clone());
            tracing::warn!(
                "peer push shutdown left permanently fenced slot(s); retaining the staging ring"
            );
            return;
        }
        let latest = match (latest_read, latest_pack) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        if let Some(until) = latest {
            if until > deadline {
                self.state.source.writer.quarantine();
                std::mem::forget(self.state.clone());
                tracing::warn!(
                    "peer push transport retirement exceeds the shutdown budget; retaining the staging ring"
                );
                return;
            }
            thread::sleep(until.saturating_duration_since(Instant::now()));
            let after = self.state.slots.now();
            self.state.slots.pool.lock().reap(after);
            self.state.pack_slots.pool.lock().reap(after);
        }
    }
}

fn requested_bytes(items: &[PushItem]) -> Result<u64, PushError> {
    items
        .iter()
        .flat_map(|item| &item.spans)
        .try_fold(0u64, |total, span| {
            span.offset
                .checked_add(span.length)
                .ok_or(PushError::Overflow)?;
            span.address
                .checked_add(span.length)
                .ok_or(PushError::Overflow)?;
            total.checked_add(span.length).ok_or(PushError::Overflow)
        })
}

struct WriteCompletion {
    done: EventSender,
    result: WriteResult,
}

impl Drop for WriteCompletion {
    fn drop(&mut self) {
        self.done.send(Event::Write(self.result));
    }
}

struct ReadPlan {
    key: ChunkKey,
    file_offset: u64,
    len: usize,
    batches: Vec<(usize, Vec<PushSpan>)>,
}

impl HolderState {
    fn has_progressing_write_worker(&self) -> bool {
        let now = self.slots.now();
        self.writes
            .lock()
            .as_ref()
            .is_some_and(|writes| writes.has_progressing_worker_at(now, self.offer_push_deadline))
    }

    fn plan(
        &self,
        incarnation: u64,
        epoch: u64,
        offer_id: u64,
        items: &[PushItem],
    ) -> Result<Vec<ReadPlan>, PushError> {
        let disk_slots = self
            .active_offers
            .lock()
            .offers
            .get(&(incarnation, epoch, offer_id))
            .map(|offer| offer.disk_slots.clone())
            .ok_or(PushError::Malformed)?;
        let mut plans: Vec<ReadPlan> = Vec::new();
        let mut index = HashMap::<ChunkKey, usize>::new();
        let mut segment_count = 0;
        let chunk_bytes = PUSH_SUBCHUNK_BYTES as u64;
        for (item_index, item) in items.iter().enumerate() {
            if disk_slots
                .get(&(item.group, item.block))
                .is_none_or(|&generation| generation != item.slot_gen)
            {
                return Err(PushError::Malformed);
            }
            let range = self
                .source
                .disk_layout
                .owned_range(item.group, item.block)
                .ok()
                .flatten()
                .filter(|range| validate_spans(&item.spans, range.size as u64))
                .ok_or(PushError::Malformed)?;
            let block_bytes = range.size as u64;
            for span in &item.spans {
                let mut offset = span.offset;
                let end = offset.checked_add(span.length).ok_or(PushError::Overflow)?;
                while offset < end {
                    segment_count += 1;
                    if segment_count > MAX_WINDOW_ROWS * 64 {
                        return Err(PushError::Malformed);
                    }
                    let key = ChunkKey {
                        incarnation,
                        epoch,
                        shard: item.group,
                        slot_id: item.block,
                        slot_gen: item.slot_gen,
                        index: offset / chunk_bytes,
                    };
                    let in_chunk = offset % chunk_bytes;
                    let start = offset - in_chunk;
                    let chunk_len = (block_bytes - start).min(chunk_bytes);
                    let length = (end - offset).min(chunk_len - in_chunk);
                    let address = span
                        .address
                        .checked_add(offset - span.offset)
                        .ok_or(PushError::Overflow)?;
                    let file_offset = (range.offset as u64)
                        .checked_add(start)
                        .ok_or(PushError::Overflow)?;
                    let plan = *index.entry(key).or_insert_with(|| {
                        let index = plans.len();
                        plans.push(ReadPlan {
                            key,
                            file_offset,
                            len: chunk_len as usize,
                            batches: Vec::new(),
                        });
                        index
                    });
                    let batches = &mut plans[plan].batches;
                    // Each PushItem is confined to one reader registration.
                    if batches.last().is_none_or(|(last, _)| *last != item_index) {
                        batches.push((item_index, Vec::new()));
                    }
                    let segments = &mut batches.last_mut().unwrap().1;
                    if let Some(prev) = segments.last_mut() {
                        if prev.offset + prev.length == in_chunk
                            && prev.address + prev.length == address
                        {
                            prev.length += length;
                            offset += length;
                            continue;
                        }
                    }
                    segments.push(PushSpan {
                        offset: in_chunk,
                        address,
                        length,
                    });
                    offset = offset.checked_add(length).ok_or(PushError::Overflow)?;
                }
            }
        }
        Ok(plans)
    }

    fn run(
        &self,
        session: &str,
        deadline: Instant,
        items: &[PushItem],
        job: &Running,
        guard: Option<&JobGuard>,
    ) -> RunOutcome {
        static PUSHES: Lanes = Lanes::new("Peer push");
        let lane = PUSHES.hold();
        let begin_ns = profile::now_ns();
        let stopped = || {
            job.cancelled.load(Ordering::Acquire)
                || self.shutting_down.load(Ordering::Acquire)
                || self.slots.now() >= deadline
        };
        if stopped() || self.source.executor.degraded() {
            return RunOutcome::RetiredFailed;
        }
        let Ok(bytes) = requested_bytes(items) else {
            return RunOutcome::RetiredFailed;
        };
        let (incarnation, epoch, offer_id) = job.offer.unwrap_or((0, 0, 0));
        let Ok(mut plans) = self.plan(incarnation, epoch, offer_id, items) else {
            return RunOutcome::RetiredFailed;
        };
        self.chunks
            .counters
            .logical
            .fetch_add(bytes, Ordering::Relaxed);
        let session: Arc<str> = Arc::from(session);
        let (send, completions) = mpsc::channel();
        let done = EventSender::new(send, self.slots.clone());
        let mut reads = HashMap::<usize, ChunkLease>::new();
        let mut ready = VecDeque::<(usize, ChunkLease)>::new();
        let write_depth = self.source.writer.write_depth().get();
        let mut writes = 0;
        let mut next = 0;
        let mut healthy = true;
        let mut unknown = false;
        let mut writes_retired_acked = false;
        loop {
            // Snapshot before attempting to acquire: a completion racing a
            // failed acquisition must leave a wake-up for this iteration.
            let observed = self.slots.progress();
            while next < plans.len()
                && reads.len() + ready.len() + writes < self.slots.max_per_job
                && healthy
                && !stopped()
                && !self.source.executor.degraded()
            {
                let plan = &plans[next];
                let Some(lease) = self.chunks.acquire(
                    &self.slots,
                    &self.source,
                    plan.key,
                    plan.file_offset,
                    plan.len,
                    (next, done.clone()),
                ) else {
                    break;
                };
                reads.insert(next, lease);
                next += 1;
            }
            let executor_broken = self.source.executor.broken();
            let executor_unhealthy =
                executor_broken || (self.source.executor.degraded() && next < plans.len());
            let shutting_down = self.shutting_down.load(Ordering::Acquire);
            if stopped() || !healthy || executor_unhealthy {
                if executor_unhealthy {
                    healthy = false;
                }
                job.cancelled.store(true, Ordering::Release);
                // Discard completed reads waiting for RDMA writes, but keep
                // in-flight Disk reads pinned in `reads` until their executor
                // completion callbacks retire so `cancel_offer()` does not
                // unpin source Disk blocks while `O_DIRECT` is still reading
                // them. Abandon `reads` only when the executor broke
                // permanently (callbacks may never arrive) or the holder is
                // shutting down (where `shutdown_with_budget` hands slot/ring
                // retirement to `CallbackEntryGuard`).
                ready.clear();
                if executor_broken || shutting_down {
                    reads.clear();
                }
                // Only send the terminal reply early while in-flight Disk reads
                // still keep `JobGuard` alive; when `reads` is empty, the loop
                // breaks immediately and `JobGuard::drop` removes/fences the
                // job before replying.
                if !writes_retired_acked && writes == 0 && !reads.is_empty() {
                    writes_retired_acked = true;
                    if let Some(guard) = guard {
                        guard.retire_writes(unknown);
                    }
                }
            }
            if reads.is_empty()
                && ready.is_empty()
                && writes == 0
                && (next == plans.len() || !healthy || stopped())
            {
                break;
            }
            let next_write = if writes < write_depth && healthy && !stopped() {
                ready.pop_front()
            } else {
                None
            };
            let (index, lease) = if let Some(item) = next_write {
                item
            } else {
                match completions.try_recv() {
                    Ok(Event::Read(index, read)) => {
                        let Some(lease) = reads.remove(&index) else {
                            continue;
                        };
                        healthy &= read;
                        if !healthy || stopped() {
                            if !healthy {
                                job.cancelled.store(true, Ordering::Release);
                            }
                            ready.clear();
                            continue;
                        }
                        if writes >= write_depth {
                            ready.push_back((index, lease));
                            continue;
                        }
                        (index, lease)
                    }
                    Ok(Event::Write(result)) => {
                        writes -= 1;
                        healthy &= result == WriteResult::Complete;
                        unknown |= result == WriteResult::Unknown;
                        continue;
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        let remaining = deadline.saturating_duration_since(self.slots.now());
                        let timeout = if remaining.is_zero() {
                            SEAL_POLL_INTERVAL
                        } else {
                            remaining.min(SEAL_POLL_INTERVAL)
                        };
                        self.slots.wait_for_progress(observed, timeout);
                        continue;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        unreachable!("worker owns the completion sender")
                    }
                }
            };
            let batches = std::mem::take(&mut plans[index].batches)
                .into_iter()
                .map(|(_, segments)| write_spans(lease.address(), &segments))
                .collect::<Option<Vec<_>>>();
            let Some(batches) = batches else {
                healthy = false;
                job.cancelled.store(true, Ordering::Release);
                ready.clear();
                continue;
            };
            let writer = self.source.writer.clone();
            let session = session.clone();
            let cancelled = job.cancelled.clone();
            let done = done.clone();
            let counters = self.chunks.counters.clone();
            let pack_slots = self.pack_slots.clone();
            let ring = self.source.ring.clone();
            let slot_bytes = self.source.slot_bytes;
            let write_guard = self.writes.lock();
            let Some(write_pool) = write_guard.as_ref() else {
                healthy = false;
                job.cancelled.store(true, Ordering::Release);
                ready.clear();
                continue;
            };
            writes += 1;
            let completion = WriteCompletion {
                done,
                result: WriteResult::Stopped,
            };
            write_pool.submit(deadline, move || {
                let mut completion = completion;
                let mut result = WriteResult::Complete;
                for mut spans in batches {
                    if cancelled.load(Ordering::Acquire) || Instant::now() >= deadline {
                        result = WriteResult::Stopped;
                        break;
                    }
                    let packed = gather_write_spans(&ring, &pack_slots, slot_bytes, &mut spans);
                    if cancelled.load(Ordering::Acquire) || Instant::now() >= deadline {
                        result = WriteResult::Stopped;
                        break;
                    }
                    result = push_stream::write(writer.as_ref(), &session, &spans, &lease);
                    if result == WriteResult::Unknown {
                        if let Some(slot) = packed {
                            slot.fence();
                        }
                    }
                    if result != WriteResult::Complete {
                        cancelled.store(true, Ordering::Release);
                        break;
                    }
                    counters
                        .written
                        .fetch_add(spans.lengths.iter().sum::<u64>(), Ordering::Relaxed);
                }
                drop(lease);
                completion.result = result;
            });
        }
        let landed = healthy && next == plans.len() && !stopped();
        if let Some(lane) = &lane {
            let outcome = if landed { "landed" } else { "stopped" };
            lane.record(
                profile::HOST,
                format!(
                    "Peer push to {session}: {} sub-chunks, {:.1} MiB, {outcome}",
                    plans.len(),
                    bytes as f64 / (1 << 20) as f64
                )
                .into(),
                begin_ns,
                profile::now_ns(),
            );
        }
        if unknown {
            self.chunks.evict_uncertain();
            RunOutcome::UnknownRetirement
        } else if landed {
            RunOutcome::Landed
        } else {
            RunOutcome::RetiredFailed
        }
    }
}

fn write_spans(base: u64, segments: &[PushSpan]) -> Option<Spans> {
    let mut spans = Spans::default();
    for segment in segments {
        let source = base.checked_add(segment.offset)?;
        let adjacent = spans
            .sources
            .last()
            .zip(spans.destinations.last())
            .zip(spans.lengths.last_mut())
            .filter(|((src, dst), len)| {
                src.checked_add(**len) == Some(source)
                    && dst.checked_add(**len) == Some(segment.address)
            });
        if let Some((_, length)) = adjacent {
            *length = length.checked_add(segment.length)?;
        } else {
            spans.sources.push(source);
            spans.destinations.push(segment.address);
            spans.lengths.push(segment.length);
        }
    }
    Some(spans)
}

/// Merge a destination-contiguous run while keeping the shared read immutable.
fn gather_write_spans(
    ring: &Memory,
    pack_slots: &Arc<Slots>,
    slot_bytes: usize,
    spans: &mut Spans,
) -> Option<SlotGuard> {
    if spans.lengths.len() < 2 || pack_slots.total == 0 {
        return None;
    }
    let mut runs = Vec::new();
    let mut first = 0;
    let mut pack_bytes = 0usize;
    while first < spans.lengths.len() {
        let mut end = first + 1;
        let mut length = spans.lengths[first];
        while end < spans.lengths.len()
            && spans.destinations[first].checked_add(length) == Some(spans.destinations[end])
        {
            length = length.checked_add(spans.lengths[end])?;
            end += 1;
        }
        if end > first + 1 {
            pack_bytes = pack_bytes.checked_add(usize::try_from(length).ok()?)?;
        }
        runs.push((first, end, length));
        first = end;
    }
    if pack_bytes == 0 || pack_bytes > slot_bytes {
        return None;
    }
    let slot = pack_slots.try_take()?;
    let mut scratch = slot.index() * slot_bytes;
    let mut packed = Spans::default();
    for (first, end, length) in runs {
        let source = if end == first + 1 {
            spans.sources[first]
        } else {
            let start = scratch;
            for index in first..end {
                let offset = spans.sources[index] as usize - ring.address();
                let length = spans.lengths[index] as usize;
                ring.copy_within(offset, scratch, length);
                scratch += length;
            }
            (ring.address() + start) as u64
        };
        packed.sources.push(source);
        packed.destinations.push(spans.destinations[first]);
        packed.lengths.push(length);
    }
    *spans = packed;
    Some(slot)
}

#[derive(Clone, Copy)]
struct CancelTiming {
    freeze_wait: Duration,
    retry_initial: Duration,
    retry_max: Duration,
    retry_budget: Duration,
}

impl Default for CancelTiming {
    fn default() -> Self {
        Self {
            freeze_wait: CANCEL_FREEZE_WAIT,
            retry_initial: CANCEL_RETRY_INITIAL,
            retry_max: CANCEL_RETRY_MAX,
            retry_budget: CANCEL_RETRY_BUDGET,
        }
    }
}

type PushWindow = (u64, Message);
type HolderWindows = (String, u16, u64, VecDeque<PushWindow>);

struct NewPushGroup {
    group_id: u64,
    requests: Vec<HolderWindows>,
    budget: Duration,
    submit_until: Instant,
    sealed: Arc<AtomicBool>,
    cancelling: Arc<AtomicBool>,
    finish: Box<dyn FnOnce(PushOutcome) + Send>,
}

enum GroupPhase {
    Waiting {
        wait_deadline: Instant,
    },
    Cancelling {
        freeze_at: Instant,
        next_retry: Instant,
        retry_interval: Duration,
        give_up_at: Instant,
        freeze_signaled: bool,
    },
}

struct PushGroup {
    pending: HashMap<u64, HolderWindows>,
    submit_until: Instant,
    sealed: Arc<AtomicBool>,
    cancelling: Arc<AtomicBool>,
    abort_reason: Option<String>,
    unknown_reason: Option<String>,
    phase: GroupPhase,
    finish: Option<Box<dyn FnOnce(PushOutcome) + Send>>,
}

fn group_cancel(job: u64, reply_to: &str, incarnation: u64) -> Message {
    if incarnation == 0 {
        Message::Cancel {
            job,
            reply_to: reply_to.to_owned(),
        }
    } else {
        Message::CancelEpoch {
            job,
            reply_to: reply_to.to_owned(),
            incarnation,
        }
    }
}

impl PushGroup {
    fn enter_cancelling(
        &mut self,
        sockets: &Sockets,
        reply_to: &str,
        now: Instant,
        timing: CancelTiming,
    ) {
        if matches!(self.phase, GroupPhase::Cancelling { .. }) {
            return;
        }
        for (&job, (host, port, incarnation, _)) in &self.pending {
            let cancel = group_cancel(job, reply_to, *incarnation);
            let _ = sockets.send(host, *port, cancel.frames());
        }
        let freeze_signaled = timing.freeze_wait.is_zero();
        if freeze_signaled {
            self.cancelling.store(true, Ordering::Release);
        }
        let effective_retry_budget = if timing.retry_budget >= CANCEL_RETRY_BUDGET {
            timing
                .retry_budget
                .max(self.submit_until.saturating_duration_since(now) + Duration::from_secs(15))
        } else {
            timing.retry_budget
        };
        self.phase = GroupPhase::Cancelling {
            freeze_at: now + timing.freeze_wait,
            next_retry: now + timing.retry_initial,
            retry_interval: timing.retry_initial,
            give_up_at: now + effective_retry_budget,
            freeze_signaled,
        };
    }

    fn complete(mut self) {
        let outcome = if let Some(reason) = self.unknown_reason {
            PushOutcome::Unknown(reason)
        } else if let Some(reason) = self.abort_reason {
            PushOutcome::Aborted(reason)
        } else if self.sealed.load(Ordering::SeqCst) {
            PushOutcome::Aborted("peer push sealed".to_owned())
        } else {
            PushOutcome::Complete
        };
        if let Some(finish) = self.finish.take() {
            finish(outcome);
        }
    }
}

fn send_next_window(
    sockets: &Sockets,
    group: &mut PushGroup,
    group_id: u64,
    mut target: HolderWindows,
    job_to_group: &mut HashMap<u64, u64>,
) -> Result<(), String> {
    if target.3.is_empty() {
        return Ok(());
    }
    if group.sealed.load(Ordering::SeqCst) {
        return Err("peer push sealed during submission".to_owned());
    }
    let Some(remaining) = group.submit_until.checked_duration_since(Instant::now()) else {
        return Err("peer push transfer deadline elapsed".to_owned());
    };
    let (job, mut request) = target.3.pop_front().unwrap();
    if let Message::Push { budget_us, .. } = &mut request {
        *budget_us = remaining.as_micros().try_into().unwrap_or(u64::MAX);
    }
    if matches!(&request, Message::Push { budget_us: 0, .. }) {
        return Err("peer push budget is zero".to_owned());
    }
    sockets
        .send(&target.0, target.1, request.frames())
        .map_err(|error| error.to_string())?;
    group.pending.insert(job, target);
    job_to_group.insert(job, group_id);
    Ok(())
}

fn drain_new_groups(
    new_groups_rx: &mpsc::Receiver<NewPushGroup>,
    sockets: &Sockets,
    reply_to: &str,
    timing: CancelTiming,
    groups: &mut HashMap<u64, PushGroup>,
    job_to_group: &mut HashMap<u64, u64>,
) {
    for new in new_groups_rx.try_iter() {
        let submit_until = new.submit_until.min(Instant::now() + new.budget);
        let mut group = PushGroup {
            pending: HashMap::with_capacity(new.requests.len()),
            submit_until,
            sealed: new.sealed,
            cancelling: new.cancelling,
            abort_reason: None,
            unknown_reason: None,
            phase: GroupPhase::Waiting {
                wait_deadline: submit_until + Duration::from_secs(1),
            },
            finish: Some(new.finish),
        };
        for target in new.requests {
            if let Err(error) =
                send_next_window(sockets, &mut group, new.group_id, target, job_to_group)
            {
                group.abort_reason = Some(error);
                break;
            }
        }
        if group.pending.is_empty() {
            group.complete();
            continue;
        }
        if group.abort_reason.is_some() {
            group.enter_cancelling(sockets, reply_to, Instant::now(), timing);
        }
        groups.insert(new.group_id, group);
    }
}

fn step_groups(
    sockets: &Sockets,
    reply_to: &str,
    timing: CancelTiming,
    groups: &mut HashMap<u64, PushGroup>,
    job_to_group: &mut HashMap<u64, u64>,
) {
    let now = Instant::now();
    let mut done_ids = Vec::new();
    for (&group_id, group) in groups.iter_mut() {
        if group.pending.is_empty() {
            done_ids.push(group_id);
            continue;
        }
        match &mut group.phase {
            GroupPhase::Waiting { wait_deadline } => {
                if group.sealed.load(Ordering::SeqCst) {
                    group
                        .abort_reason
                        .get_or_insert_with(|| "peer push sealed".to_owned());
                    group.enter_cancelling(sockets, reply_to, now, timing);
                } else if now >= *wait_deadline {
                    group
                        .abort_reason
                        .get_or_insert_with(|| "the push did not finish in its budget".to_owned());
                    group.enter_cancelling(sockets, reply_to, now, timing);
                }
            }
            GroupPhase::Cancelling {
                freeze_at,
                next_retry,
                retry_interval,
                give_up_at,
                freeze_signaled,
            } => {
                if !*freeze_signaled && now >= *freeze_at {
                    group.cancelling.store(true, Ordering::Release);
                    *freeze_signaled = true;
                }
                if now >= *give_up_at {
                    // Holder never acknowledged cancellation within the retry
                    // budget (e.g. crashed or restarted onto a new ephemeral
                    // port). Resolve as Unknown so the landing stays safely
                    // frozen while reclaiming reader dispatcher resources.
                    group.unknown_reason.get_or_insert_with(|| {
                        "peer push cancellation went unacknowledged; remote write retirement unknown"
                            .to_owned()
                    });
                    done_ids.push(group_id);
                    continue;
                }
                if now >= *next_retry {
                    for (&job, (host, port, incarnation, _)) in &group.pending {
                        let cancel = group_cancel(job, reply_to, *incarnation);
                        let _ = sockets.send(host, *port, cancel.frames());
                    }
                    *retry_interval = (*retry_interval * 2).min(timing.retry_max);
                    *next_retry = now + *retry_interval;
                }
            }
        }
    }
    for group_id in done_ids {
        if let Some(group) = groups.remove(&group_id) {
            for job in group.pending.keys() {
                job_to_group.remove(job);
            }
            group.complete();
        }
    }
}

/// A rank's push endpoint: it serves the pushes of a holder with a Disk tier
/// and receives the answers its own reads' pushes wait for.
pub struct PushEndpoint {
    name: String,
    sockets: Option<Arc<Sockets>>,
    holder: Arc<Mutex<Option<Arc<Holder>>>>,
    new_groups: Option<mpsc::Sender<NewPushGroup>>,
    wake: Option<mpsc::Sender<Vec<Bytes>>>,
    outgoing_shutdown: Arc<AtomicBool>,
    #[allow(dead_code)]
    cancel_timing: Arc<Mutex<CancelTiming>>,
    next_job: AtomicU64,
    next_group: AtomicU64,
    dispatcher: Option<thread::JoinHandle<()>>,
    legacy_rejections: Arc<AtomicU64>,
}

/// An endpoint that could not start.
#[derive(Debug, thiserror::Error)]
pub enum PushError {
    /// The socket did not bind.
    #[error("the peer push endpoint: {0}")]
    Net(#[from] NetError),
    /// A thread did not start.
    #[error("starting the peer push thread: {0}")]
    Thread(#[from] std::io::Error),
    /// A legacy push lacks a holder epoch and allocation generations.
    #[error("legacy unauthenticated peer push rejected")]
    LegacyUnauthenticatedPushRejected,
    /// Invalid push window.
    #[error("malformed peer push message")]
    Malformed,
    /// An offset or payload byte total overflows.
    #[error("peer push byte count or address overflows u64")]
    Overflow,
    /// A sub-chunk failed seal verification.
    #[error("peer push seal verification: {0}")]
    Seal(String),
    /// The holder's settings are inconsistent.
    #[error("peer push settings: {0}")]
    Settings(String),
}

impl PushEndpoint {
    /// Bind on `bind_host` at `port` (0: the OS picks); other ranks reach it
    /// at `advertised_host`. `incarnation` keeps job ids of a restarted rank
    /// apart.
    pub fn bind(
        bind_host: &str,
        port: u16,
        advertised_host: &str,
        incarnation: u64,
    ) -> Result<Self, PushError> {
        let (incoming, received) = mpsc::channel::<Vec<Bytes>>();
        let wake = incoming.clone();
        let (new_groups_tx, new_groups_rx) = mpsc::channel::<NewPushGroup>();
        let sockets = Arc::new(Sockets::start_at(bind_host, port, incoming)?);
        let name = crate::peer::net::join_endpoint(advertised_host, sockets.port());
        let holder: Arc<Mutex<Option<Arc<Holder>>>> = Arc::new(Mutex::new(None));
        let cancel_timing = Arc::new(Mutex::new(CancelTiming::default()));
        let legacy_rejections = Arc::new(AtomicU64::new(0));
        let outgoing_shutdown = Arc::new(AtomicBool::new(false));
        let dispatcher = {
            let legacy_rejections = legacy_rejections.clone();
            let outgoing_shutdown = outgoing_shutdown.clone();
            let (sockets_weak, holder, cancel_timing, local_name) = (
                Arc::downgrade(&sockets),
                holder.clone(),
                cancel_timing.clone(),
                name.clone(),
            );
            thread::Builder::new()
                .name("ts-peer-push".to_owned())
                .spawn(move || {
                    let mut groups: HashMap<u64, PushGroup> = HashMap::new();
                    let mut job_to_group: HashMap<u64, u64> = HashMap::new();
                    let mut shutdown_deadline: Option<Instant> = None;
                    loop {
                        let wait = if let Some(deadline) = shutdown_deadline {
                            deadline
                                .saturating_duration_since(Instant::now())
                                .min(SEAL_POLL_INTERVAL)
                        } else if groups.is_empty() {
                            Duration::from_millis(100)
                        } else {
                            SEAL_POLL_INTERVAL
                        };
                        let recv_res = received.recv_timeout(wait);
                        let Some(sockets) = sockets_weak.upgrade() else {
                            for (_, mut group) in groups.drain() {
                                group.unknown_reason.get_or_insert_with(|| {
                                    "push endpoint shut down before remote push retired".to_owned()
                                });
                                group.complete();
                            }
                            break;
                        };
                        let timing = *cancel_timing.lock();
                        let shutting_down = outgoing_shutdown.load(Ordering::Acquire);
                        if shutting_down {
                            for new in new_groups_rx.try_iter() {
                                (new.finish)(PushOutcome::Aborted(
                                    "push endpoint is closed".to_owned(),
                                ));
                            }
                        } else {
                            drain_new_groups(
                                &new_groups_rx,
                                &sockets,
                                &local_name,
                                timing,
                                &mut groups,
                                &mut job_to_group,
                            );
                        }
                        match recv_res {
                            Ok(frames) if !frames.is_empty() => match Message::parse(&frames) {
                                Ok(Message::Push {
                                    job,
                                    offer,
                                    reply_to,
                                    session,
                                    budget_us,
                                    items,
                                }) => {
                                    let serving = holder.lock().clone();
                                    match serving {
                                        Some(h) => h.enqueue(
                                            sockets_weak.clone(),
                                            JobKey { reply_to, job },
                                            offer,
                                            session,
                                            Duration::from_micros(budget_us),
                                            items,
                                        ),
                                        None => send(
                                            &sockets,
                                            &reply_to,
                                            &Message::Done { job, ok: false },
                                        ),
                                    }
                                }
                                Ok(Message::CancelEpoch {
                                    job,
                                    reply_to,
                                    incarnation,
                                }) => {
                                    let serving = holder.lock().clone();
                                    let key = JobKey { reply_to, job };
                                    match serving {
                                        Some(h) => {
                                            let current =
                                                h.state.incarnation.load(Ordering::Acquire);
                                            if current != 0 && current == incarnation {
                                                h.cancel(&sockets, key);
                                            } else {
                                                send(
                                                    &sockets,
                                                    &key.reply_to,
                                                    &Message::Unknown { job },
                                                );
                                            }
                                        }
                                        None => send(
                                            &sockets,
                                            &key.reply_to,
                                            &Message::Unknown { job },
                                        ),
                                    }
                                }
                                Ok(Message::Cancel { job, reply_to }) => {
                                    let serving = holder.lock().clone();
                                    match serving {
                                        Some(h) => h.cancel(&sockets, JobKey { reply_to, job }),
                                        None => {
                                            send(&sockets, &reply_to, &Message::Cancelled { job })
                                        }
                                    }
                                }
                                Ok(
                                    answer @ (Message::Done { .. }
                                    | Message::Cancelled { .. }
                                    | Message::Unknown { .. }),
                                ) => {
                                    let job = match answer {
                                        Message::Done { job, .. }
                                        | Message::Cancelled { job }
                                        | Message::Unknown { job } => job,
                                        _ => unreachable!(),
                                    };
                                    if let Some(group_id) = job_to_group.remove(&job) {
                                        if let Some(group) = groups.get_mut(&group_id) {
                                            let target = group.pending.remove(&job);
                                            let in_cancelling = matches!(
                                                group.phase,
                                                GroupPhase::Cancelling { .. }
                                            );
                                            match answer {
                                                Message::Done { ok: true, .. } => {
                                                    if !in_cancelling {
                                                        if let Some(target) = target {
                                                            if let Err(error) = send_next_window(
                                                                &sockets,
                                                                group,
                                                                group_id,
                                                                target,
                                                                &mut job_to_group,
                                                            ) {
                                                                group.abort_reason = Some(error);
                                                            }
                                                        }
                                                    }
                                                }
                                                Message::Done { ok: false, .. } => {
                                                    if !in_cancelling {
                                                        group.abort_reason.get_or_insert_with(
                                                            || {
                                                                "the holder could not push"
                                                                    .to_owned()
                                                            },
                                                        );
                                                    }
                                                }
                                                Message::Cancelled { .. } => {
                                                    if !in_cancelling {
                                                        group.abort_reason.get_or_insert_with(
                                                            || {
                                                                "the holder cancelled the push"
                                                                    .to_owned()
                                                            },
                                                        );
                                                    }
                                                }
                                                Message::Unknown { .. } => {
                                                    group.unknown_reason.get_or_insert_with(|| {
                                                        "the holder push retired with unknown write state"
                                                            .to_owned()
                                                    });
                                                }
                                                _ => {}
                                            }
                                            if !group.pending.is_empty()
                                                && (group.abort_reason.is_some()
                                                    || group.unknown_reason.is_some())
                                            {
                                                group.enter_cancelling(
                                                    &sockets,
                                                    &local_name,
                                                    Instant::now(),
                                                    timing,
                                                );
                                            }
                                            if group.pending.is_empty() {
                                                if let Some(done_group) = groups.remove(&group_id) {
                                                    done_group.complete();
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(PushError::LegacyUnauthenticatedPushRejected) => {
                                    legacy_rejections.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(error) => tracing::warn!(%error, "peer push message dropped"),
                            },
                            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                        if let Some(holder) = holder.lock().as_ref() {
                            holder.state.chunks.expire_idle();
                        }
                        if shutting_down {
                            let now = Instant::now();
                            let deadline = *shutdown_deadline.get_or_insert_with(|| {
                                now + super::SHUTDOWN_BUDGET.min(timing.retry_budget)
                            });
                            for group in groups.values_mut() {
                                group.sealed.store(true, Ordering::SeqCst);
                                group
                                    .abort_reason
                                    .get_or_insert_with(|| "push endpoint shutting down".to_owned());
                                group.enter_cancelling(&sockets, &local_name, now, timing);
                            }
                            if !groups.is_empty() {
                                step_groups(
                                    &sockets,
                                    &local_name,
                                    timing,
                                    &mut groups,
                                    &mut job_to_group,
                                );
                            }
                            if groups.is_empty() {
                                break;
                            }
                            if Instant::now() >= deadline {
                                for (_, mut group) in groups.drain() {
                                    group.unknown_reason.get_or_insert_with(|| {
                                        "push endpoint shut down before remote push retired"
                                            .to_owned()
                                    });
                                    group.complete();
                                }
                                break;
                            }
                        } else if !groups.is_empty() {
                            step_groups(
                                &sockets,
                                &local_name,
                                timing,
                                &mut groups,
                                &mut job_to_group,
                            );
                        }
                    }
                })?
        };
        Ok(Self {
            name,
            sockets: Some(sockets),
            holder,
            new_groups: Some(new_groups_tx),
            wake: Some(wake),
            outgoing_shutdown,
            cancel_timing,
            next_job: AtomicU64::new(incarnation << 32),
            next_group: AtomicU64::new(1),
            dispatcher: Some(dispatcher),
            legacy_rejections,
        })
    }

    /// Where other ranks reach this endpoint.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Serve pushes of `source`'s Disk pages from now on.
    pub fn serve(&self, source: PushSource) -> Result<(), PushError> {
        self.serve_bounded(
            source,
            Duration::from_millis(super::DEFAULT_RETIREMENT_BOUND_MS.into()),
        )
    }

    /// Use the peer retirement bound for Disk offer pins and transport access
    /// to staging slots. Disk reads hold their slots until executor retirement.
    pub fn serve_bounded(&self, source: PushSource, bound: Duration) -> Result<(), PushError> {
        self.start_holder(|| {
            Holder::with_bound(source, OFFER_PUSH_ACCEPT_WINDOW, OFFER_PUSH_DEADLINE, bound)
        })
    }

    #[cfg(test)]
    fn serve_with_offer_windows(
        &self,
        source: PushSource,
        accept_window: Duration,
        push_deadline: Duration,
    ) -> Result<(), PushError> {
        self.start_holder(|| {
            Holder::new_with_offer_windows(source, accept_window, push_deadline, None)
        })
    }

    fn start_holder(
        &self,
        create: impl FnOnce() -> Result<Holder, String>,
    ) -> Result<(), PushError> {
        let mut holder = self.holder.lock();
        if holder.is_some() {
            return Err(PushError::Settings(
                "push endpoint is already serving".into(),
            ));
        }
        *holder = Some(Arc::new(create().map_err(PushError::Settings)?));
        Ok(())
    }

    /// Authorize pushes tagged with `(incarnation, epoch, offer_id)` once pinned.
    pub fn activate_offer(
        &self,
        incarnation: u64,
        epoch: u64,
        offer_id: u64,
        pages: &[PeerPageView],
    ) {
        if let Some(holder) = self.holder.lock().as_ref() {
            holder.activate_offer(incarnation, epoch, offer_id, pages);
        }
    }

    /// Authorize pushes for the negotiated submission window.
    pub fn activate_offer_for(
        &self,
        incarnation: u64,
        epoch: u64,
        offer_id: u64,
        pages: &[PeerPageView],
        submit_window: Duration,
    ) {
        if let Some(holder) = self.holder.lock().as_ref() {
            let extension = submit_window.saturating_sub(super::v1::SUBMIT_WINDOW);
            holder.activate_offer_with_extension(incarnation, epoch, offer_id, pages, extension);
        }
    }

    /// Revoke authorization for `(incarnation, epoch, offer_id)` and cancel queued/in-flight
    /// pushes. Returns `true` once zero jobs for that offer remain in flight.
    pub fn cancel_offer(&self, incarnation: u64, epoch: u64, offer_id: u64) -> bool {
        self.holder
            .lock()
            .as_ref()
            .is_none_or(|holder| holder.cancel_offer(incarnation, epoch, offer_id))
    }

    /// Whether the active holder can currently serve Disk-tier pushes.
    pub fn can_serve_disk(&self) -> bool {
        self.holder
            .lock()
            .as_ref()
            .is_some_and(|holder| holder.can_serve_disk())
    }

    /// Current holder push counters, including legacy-frame rejections.
    pub fn stats(&self) -> PushStats {
        let mut stats = self
            .holder
            .lock()
            .as_ref()
            .map_or_else(PushStats::default, |holder| {
                holder.state.chunks.counters.snapshot()
            });
        stats.legacy_rejections = self.legacy_rejections.load(Ordering::Relaxed);
        stats
    }

    /// Simulate an unknown-retirement fence overflow for `key` in tests.
    #[cfg(test)]
    fn force_unknown_overflow_for_test(&self, reply_to: &str, job: u64) {
        if let Some(holder) = self.holder.lock().as_ref() {
            holder.state.fenced.lock().record_unknown_overflow(JobKey {
                reply_to: reply_to.to_owned(),
                job,
            });
        }
    }

    /// Override idle ChunkCache retention in tests so wall-clock jitter cannot
    /// expire cached subchunks before selective invalidation assertions run.
    #[cfg(test)]
    fn set_chunk_cache_retention_for_test(&self, retention: Duration) {
        if let Some(holder) = self.holder.lock().as_ref() {
            holder.state.chunks.set_retention(retention);
        }
    }

    /// Override cancel freeze/retry timings in unit and integration tests.
    #[cfg(test)]
    pub fn set_cancel_timing_for_test(
        &self,
        freeze_wait: Duration,
        retry_initial: Duration,
        retry_max: Duration,
        retry_budget: Duration,
    ) {
        *self.cancel_timing.lock() = CancelTiming {
            freeze_wait,
            retry_initial,
            retry_max,
            retry_budget,
        };
    }

    /// `(free, total)` staging-ring slot counts on the active holder, if serving.
    #[cfg(test)]
    pub fn push_ring_slot_counts(&self) -> Option<(usize, usize)> {
        let holder = self.holder.lock().clone()?;
        holder.state.chunks.evict_idle();
        let free = holder.state.slots.free_count();
        Some((free, holder.state.slots.total))
    }

    /// `(free, total)` pack-slot counts on the active holder, if serving.
    #[cfg(test)]
    pub fn push_pack_slot_counts(&self) -> Option<(usize, usize)> {
        let holder = self.holder.lock().clone()?;
        let free = holder.state.pack_slots.free_count();
        Some((free, holder.state.pack_slots.total))
    }

    /// Number of currently registered active push jobs on the holder.
    #[cfg(test)]
    pub fn active_push_jobs(&self) -> usize {
        self.holder
            .lock()
            .as_ref()
            .map_or(0, |holder| holder.state.running.lock().len())
    }

    fn shutdown_holder(&self, budget: Duration) {
        // The dispatcher still consults this holder while workers shut down.
        // Detached workers keep their registrations until their writes retire.
        let holder = self.holder.lock().clone();
        if let Some(holder) = holder {
            holder.shutdown_with_budget(budget);
        }
    }
}

impl Drop for PushEndpoint {
    fn drop(&mut self) {
        self.shutdown_holder(ts_disk::CLOSE_TIMEOUT);
        self.new_groups.take();
        self.outgoing_shutdown.store(true, Ordering::Release);
        if let Some(wake) = self.wake.take() {
            let _ = wake.send(Vec::new());
        }
        // Keep `sockets` alive until the dispatcher drains or times out active
        // outgoing push cancellations.
        if let Some(dispatcher) = self.dispatcher.take() {
            let _ = dispatcher.join();
        }
        self.sockets.take();
        self.holder.lock().take();
    }
}

impl PagePusher for PushEndpoint {
    fn activate_offer_for(
        &self,
        incarnation: u64,
        epoch: u64,
        offer_id: u64,
        pages: &[PeerPageView],
        submit_window: Duration,
    ) {
        PushEndpoint::activate_offer_for(self, incarnation, epoch, offer_id, pages, submit_window);
    }

    fn cancel_offer(&self, incarnation: u64, epoch: u64, offer_id: u64) -> bool {
        PushEndpoint::cancel_offer(self, incarnation, epoch, offer_id)
    }

    fn can_serve_disk(&self) -> bool {
        PushEndpoint::can_serve_disk(self)
    }

    fn push_stats(&self) -> PushStats {
        self.stats()
    }

    fn push(
        &self,
        offer: (u64, u64, u64),
        endpoint: &str,
        session: &str,
        budget: Duration,
        items: Vec<PushItem>,
    ) -> Result<(), String> {
        let bytes = requested_bytes(&items).map_err(|error| error.to_string())?;
        let budget = transfer_timeout(bytes, budget).min(MAX_PUSH_BUDGET);
        let target = PushTarget {
            endpoint: endpoint.into(),
            session: session.into(),
            holder_incarnation: offer.0,
            holder_epoch: offer.1,
            offer_id: offer.2,
            items,
        };
        match self.push_many(
            vec![target],
            budget,
            Instant::now() + budget,
            &AtomicBool::new(false),
        ) {
            PushOutcome::Complete => Ok(()),
            PushOutcome::Aborted(error) | PushOutcome::Unknown(error) => Err(error),
        }
    }

    fn start_push_many(
        &self,
        targets: Vec<PushTarget>,
        budget: Duration,
        submit_until: Instant,
        sealed: Arc<AtomicBool>,
        cancelling: Arc<AtomicBool>,
        finish: Box<dyn FnOnce(PushOutcome) + Send>,
    ) {
        if self.outgoing_shutdown.load(Ordering::Acquire) {
            finish(PushOutcome::Aborted("push endpoint is closed".to_owned()));
            return;
        }
        if targets.is_empty() {
            let outcome = if sealed.load(Ordering::SeqCst) {
                PushOutcome::Aborted("peer push sealed".to_owned())
            } else {
                PushOutcome::Complete
            };
            finish(outcome);
            return;
        }
        if budget.as_micros() == 0 {
            finish(PushOutcome::Aborted("peer push budget is zero".to_owned()));
            return;
        }
        let (Some(new_groups), Some(wake)) = (self.new_groups.as_ref(), self.wake.as_ref()) else {
            finish(PushOutcome::Aborted("push endpoint is closed".to_owned()));
            return;
        };
        if self.sockets.is_none() {
            finish(PushOutcome::Aborted("push endpoint is closed".to_owned()));
            return;
        }
        if sealed.load(Ordering::SeqCst) {
            finish(PushOutcome::Aborted(
                "peer push sealed before submission".to_owned(),
            ));
            return;
        }
        let mut requests = Vec::with_capacity(targets.len());
        let mut total_bytes = 0u64;
        for target in targets {
            let bytes = target
                .bytes()
                .ok()
                .and_then(|bytes| total_bytes.checked_add(bytes));
            let Some(bytes) = bytes else {
                finish(PushOutcome::Aborted(PushError::Overflow.to_string()));
                return;
            };
            total_bytes = bytes;
            let (host, port) = match split_endpoint(&target.endpoint) {
                Ok((host, port)) => (host.to_owned(), port),
                Err(error) => {
                    finish(PushOutcome::Aborted(error.to_string()));
                    return;
                }
            };
            let windows = push_windows(target.items)
                .into_iter()
                .map(|items| {
                    let job = self.next_job.fetch_add(1, Ordering::Relaxed);
                    (
                        job,
                        Message::Push {
                            job,
                            offer: (
                                target.holder_incarnation,
                                target.holder_epoch,
                                target.offer_id,
                            ),
                            reply_to: self.name.clone(),
                            session: target.session.clone(),
                            budget_us: 0,
                            items,
                        },
                    )
                })
                .collect();
            requests.push((host, port, target.holder_incarnation, windows));
        }
        let effective_budget = transfer_timeout(total_bytes, budget).min(MAX_PUSH_BUDGET);
        let group_id = self.next_group.fetch_add(1, Ordering::Relaxed);
        let group = NewPushGroup {
            group_id,
            requests,
            budget: effective_budget,
            submit_until,
            sealed,
            cancelling,
            finish,
        };
        match new_groups.send(group) {
            Ok(()) => {
                let _ = wake.send(Vec::new());
            }
            Err(mpsc::SendError(group)) => {
                (group.finish)(PushOutcome::Aborted("push endpoint is closed".to_owned()));
            }
        }
    }

    fn wake_outgoing(&self) {
        if let Some(wake) = self.wake.as_ref() {
            let _ = wake.send(Vec::new());
        }
    }

    fn push_many(
        &self,
        targets: Vec<PushTarget>,
        budget: Duration,
        submit_until: Instant,
        sealed: &AtomicBool,
    ) -> PushOutcome {
        let (tx, rx) = mpsc::channel();
        let sealed_bridge = Arc::new(AtomicBool::new(sealed.load(Ordering::SeqCst)));
        let cancelling = Arc::new(AtomicBool::new(false));
        self.start_push_many(
            targets,
            budget,
            submit_until,
            sealed_bridge.clone(),
            cancelling,
            Box::new(move |outcome| {
                let _ = tx.send(outcome);
            }),
        );
        loop {
            if sealed.load(Ordering::SeqCst) {
                sealed_bridge.store(true, Ordering::SeqCst);
            }
            match rx.recv_timeout(SEAL_POLL_INTERVAL) {
                Ok(outcome) => return outcome,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return PushOutcome::Unknown("push endpoint dispatcher closed".to_owned());
                }
            }
        }
    }
}

fn push_windows(items: Vec<PushItem>) -> Vec<Vec<PushItem>> {
    let mut windows = Vec::new();
    let mut window = Vec::new();
    let mut rows = 0;
    for item in items {
        let mut spans = item.spans.into_iter();
        while spans.len() > 0 {
            let take = spans.len().min(MAX_WINDOW_ROWS - rows);
            window.push(PushItem {
                group: item.group,
                block: item.block,
                slot_gen: item.slot_gen,
                spans: spans.by_ref().take(take).collect(),
            });
            rows += take;
            if rows == MAX_WINDOW_ROWS {
                windows.push(std::mem::take(&mut window));
                rows = 0;
            }
        }
    }
    if !window.is_empty() {
        windows.push(window);
    }
    windows
}

fn send(sockets: &Sockets, endpoint: &str, message: &Message) {
    let sent = split_endpoint(endpoint)
        .map_err(|error| error.to_string())
        .and_then(|(host, port)| {
            sockets
                .send(host, port, message.frames())
                .map_err(|error| error.to_string())
        });
    if let Err(error) = sent {
        tracing::warn!(endpoint, %error, "peer push answer not sent");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ts_disk::{Direction, Io, Job};

    fn pinned_slots() -> Vec<PeerPageView> {
        (0..2)
            .flat_map(|group_id| {
                (1..=32).map(move |block_id| PeerPageView {
                    group_id,
                    block_id,
                    slot: block_id,
                    tier: PeerTier::Disk,
                    slot_gen: 1,
                })
            })
            .collect()
    }

    #[test]
    fn wire_codec_validation_fencing_and_cancel_race() {
        let v3_push = Message::Push {
            job: (7 << 32) + 2,
            offer: (99, 1, 42),
            reply_to: "10.0.0.3:7200".into(),
            session: "10.0.0.3:12345".into(),
            budget_us: 2_000_000,
            items: vec![PushItem {
                slot_gen: 1,
                group: 1,
                block: 42,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 1 << 40,
                    length: 4096,
                }],
            }],
        };
        let mut obsolete = v3_push.frames();
        obsolete[0] = Bytes::from_static(b"p");
        assert!(Message::decode(&obsolete).is_none());
        assert_eq!(v3_push.frames()[0].as_ref(), PUSH_V3);
        for msg in [
            v3_push,
            Message::Cancel {
                job: 3,
                reply_to: "[::1]:7200".into(),
            },
            Message::CancelEpoch {
                job: 3,
                reply_to: "[::1]:7200".into(),
                incarnation: 7,
            },
            Message::Done { job: 3, ok: true },
            Message::Done { job: 4, ok: false },
            Message::Cancelled { job: 3 },
            Message::Unknown { job: 5 },
        ] {
            assert_eq!(Message::decode(&msg.frames()), Some(msg));
        }
        assert_eq!(
            Message::decode(&[Bytes::from_static(b"?"), Bytes::new()]),
            None
        );

        assert!(validate_spans(
            &[PushSpan {
                offset: 0,
                address: 1 << 20,
                length: 4096
            }],
            4096
        ));
        assert!(!validate_spans(
            &[PushSpan {
                offset: 0,
                address: 1 << 20,
                length: 0
            }],
            4096
        ));
        assert!(!validate_spans(
            &[PushSpan {
                offset: 2048,
                address: 1 << 20,
                length: 4096
            }],
            4096
        ));
        assert!(!validate_spans(
            &[PushSpan {
                offset: u64::MAX - 16,
                address: 1 << 20,
                length: 32
            }],
            4096
        ));
        assert!(!validate_spans(
            &[PushSpan {
                offset: 0,
                address: u64::MAX - 16,
                length: 32
            }],
            4096
        ));

        let mut fenced = FencedJobs::default();
        let a = JobKey {
            reply_to: "10.0.0.1:7200".into(),
            job: 42,
        };
        let b = JobKey {
            reply_to: "10.0.0.2:7200".into(),
            job: 42,
        };
        fenced.insert(a.clone(), false);
        assert!(fenced.contains(&a) && !fenced.may_be_unknown(&a) && !fenced.contains(&b));
        fenced.insert(b.clone(), true);
        assert!(fenced.contains(&b) && fenced.may_be_unknown(&b));
        for job in 0..(MAX_FENCED_JOBS as u64 + 100) {
            fenced.insert(
                JobKey {
                    reply_to: "10.0.0.3:7200".into(),
                    job,
                },
                false,
            );
        }
        assert!(!fenced.contains(&a));
        // Unknown-retirement entries must never be evicted by clean FIFO traffic.
        assert!(fenced.contains(&b) && fenced.may_be_unknown(&b));
        assert!(fenced.contains(&JobKey {
            reply_to: "10.0.0.3:7200".into(),
            job: MAX_FENCED_JOBS as u64 + 99
        }));

        let r1 = Running::new(None);
        assert_eq!(r1.cancel("r1".into()), None);
        assert_eq!(r1.retire_writes(false), Some("r1".into()));
        let r2 = Running::new(None);
        assert_eq!(r2.retire_writes(false), None);
        assert_eq!(r2.cancel("r2".into()), Some(("r2".into(), false)));
        let r3 = Running::new(None);
        assert_eq!(r3.retire_writes(true), None);
        assert_eq!(r3.cancel("r3".into()), Some(("r3".into(), true)));
    }

    #[test]
    fn split_mr_dedup_slot_reclaim_and_queue_overflow() {
        use std::{path::PathBuf, sync::atomic::AtomicUsize};
        use ts_disk::{Backend, DiskFile, ExecutorConfig, Memory};
        use ts_l3::{GroupLayout, HostLayout};

        const BLOCK: usize = 4096;
        struct TempDisk(PathBuf);
        impl Drop for TempDisk {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let temp = TempDisk(dir.join(format!(
            "ts-push-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        )));
        let disk_file = DiskFile::create(&temp.0, (4 * BLOCK) as u64).unwrap();
        let ring = Arc::new(Memory::map(2 * BLOCK).unwrap());
        let mut seed_mem = Memory::map(2 * BLOCK).unwrap();
        let pattern: Vec<u8> = (0..BLOCK).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        seed_mem.write_at(0, &pattern);
        seed_mem.write_at(BLOCK, &[0xBB; BLOCK]);

        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[
                    (ring.address(), ring.size()),
                    (seed_mem.address(), seed_mem.size()),
                ],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: seed_mem.address(),
                        len: 2 * BLOCK,
                    }],
                },
                move |r| {
                    let _ = tx.send(r.outcome);
                },
            )
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));

        type RecordedWrite = Vec<(u64, Vec<u8>)>;
        struct MockWriter {
            ring: Arc<Memory>,
            fail: AtomicBool,
            calls: Mutex<Vec<RecordedWrite>>,
            hold: (std::sync::Mutex<bool>, std::sync::Condvar),
            entered: AtomicUsize,
        }
        impl PageWriter for MockWriter {
            fn write(&self, _: &str, spans: &Spans) -> Result<(), String> {
                self.entered.fetch_add(1, Ordering::SeqCst);
                let held = self.hold.0.lock().unwrap();
                let _held = self.hold.1.wait_while(held, |b| *b).unwrap();
                if self.fail.load(Ordering::Acquire) {
                    return Err("simulated RDMA fault".into());
                }
                let mut batch = Vec::new();
                for ((&src, &dst), &len) in spans
                    .sources
                    .iter()
                    .zip(&spans.destinations)
                    .zip(&spans.lengths)
                {
                    let mut buf = vec![0u8; len as usize];
                    self.ring
                        .read_at(src as usize - self.ring.address(), &mut buf);
                    batch.push((dst, buf));
                }
                self.calls.lock().push(batch);
                Ok(())
            }
        }

        let writer = Arc::new(MockWriter {
            ring: ring.clone(),
            fail: AtomicBool::new(false),
            calls: Mutex::new(Vec::new()),
            hold: (std::sync::Mutex::new(false), std::sync::Condvar::new()),
            entered: AtomicUsize::new(0),
        });
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 1).unwrap();
        holder
            .serve_bounded(
                PushSource {
                    executor: executor.clone(),
                    disk_layout: HostLayout {
                        groups: vec![GroupLayout {
                            packing: 1,
                            block_bytes: BLOCK,
                            shard_count: 1,
                        }],
                        lcm_block_bytes: BLOCK,
                        num_lcm_blocks: 4,
                        owner_rank: 0,
                        tp_rank: 0,
                    },
                    writer: writer.clone(),
                    ring: ring.clone(),
                    slot_bytes: BLOCK,
                    pack_slots: 0,
                    read_ahead: 24,
                    verifier: None,
                },
                Duration::from_secs(5),
            )
            .unwrap();
        let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 2).unwrap();

        // 1. 3 PushItems naming block 1 -> 1 deduplicated NVMe read + 3 MR write batches.
        holder.activate_offer(1, 1, 1, &pinned_slots());
        let split = vec![
            PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 100_000,
                    length: 1024,
                }],
            },
            PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 1024,
                    address: 200_000,
                    length: 1024,
                }],
            },
            PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 2048,
                    address: 300_000,
                    length: 2048,
                }],
            },
        ];
        assert_eq!(
            reader.push(
                (1, 1, 1),
                holder.name(),
                "s1",
                Duration::from_secs(5),
                split
            ),
            Ok(())
        );
        assert_eq!(executor.stats().read_jobs, 1);
        assert_eq!(writer.calls.lock().len(), 3);

        // 2. Write fault to one unreachable reader quarantines the faulted slot
        //    so unretired writes cannot read overwritten memory, while healthy
        //    readers continue on the remaining staging slot.
        writer.fail.store(true, Ordering::Release);
        let one = |blk| {
            vec![PushItem {
                slot_gen: 1,
                group: 0,
                block: blk,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 400_000,
                    length: BLOCK as u64,
                }],
            }]
        };
        assert!(reader
            .push(
                (1, 1, 1),
                holder.name(),
                "s2",
                Duration::from_secs(2),
                one(1)
            )
            .is_err());
        assert_eq!(holder.push_ring_slot_counts(), Some((1, 2)));
        writer.fail.store(false, Ordering::Release);
        assert_eq!(
            reader.push(
                (1, 1, 1),
                holder.name(),
                "s3",
                Duration::from_secs(2),
                one(2)
            ),
            Ok(())
        );

        // 3. Overflowing 2 workers + MAX_QUEUED_PUSHES rejects cleanly without blocking.
        *writer.hold.0.lock().unwrap() = true;
        writer.entered.store(0, Ordering::SeqCst);
        let (qtx, qrx) = mpsc::channel::<Vec<Bytes>>();
        let raw_client = Sockets::start_at("127.0.0.1", 0, qtx).unwrap();
        let reply_ep = format!("127.0.0.1:{}", raw_client.port());
        let (h_host, h_port) = split_endpoint(holder.name()).unwrap();
        let total = 2 + MAX_QUEUED_PUSHES;
        for i in 0..total {
            let msg = Message::Push {
                job: (900u64 << 32) | (i as u64 + 1),
                offer: (1, 1, 1),
                reply_to: reply_ep.clone(),
                session: format!("q{i}"),
                budget_us: 30_000_000,
                items: one(1),
            };
            raw_client.send(h_host, h_port, msg.frames()).unwrap();
        }
        let wait = Instant::now();
        while writer.entered.load(Ordering::Acquire) < 1 || holder.active_push_jobs() < total {
            assert!(wait.elapsed() < Duration::from_secs(15));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(reader
            .push(
                (1, 1, 1),
                holder.name(),
                "ovf",
                Duration::from_secs(5),
                one(1)
            )
            .is_err());
        *writer.hold.0.lock().unwrap() = false;
        writer.hold.1.notify_all();
        for _ in 0..total {
            let reply = Message::decode(&qrx.recv_timeout(Duration::from_secs(15)).unwrap());
            assert!(
                matches!(reply, Some(Message::Done { ok: true, .. })),
                "expected Done{{ok:true}}, got {reply:?}"
            );
        }
    }

    #[test]
    fn cancel_ack_then_next_job_completes_and_wakes_waiters() {
        let (htx, hrx) = mpsc::channel();
        let mock = Arc::new(Sockets::start_at("127.0.0.1", 0, htx).unwrap());
        let addr = format!("127.0.0.1:{}", mock.port());
        let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 41).unwrap();
        let m2 = mock.clone();
        let driver = thread::spawn(move || {
            let Message::Push {
                job: j1,
                reply_to: r1,
                ..
            } = Message::decode(&hrx.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap()
            else {
                panic!()
            };
            assert_eq!(
                Message::decode(&hrx.recv_timeout(Duration::from_secs(5)).unwrap()),
                Some(Message::CancelEpoch {
                    job: j1,
                    incarnation: 1,
                    reply_to: r1.clone()
                })
            );
            send(&m2, &r1, &Message::Cancelled { job: j1 });
            let Message::Push {
                job: j2,
                reply_to: r2,
                ..
            } = Message::decode(&hrx.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap()
            else {
                panic!()
            };
            send(&m2, &r2, &Message::Done { job: j2, ok: true });
        });
        let items = vec![PushItem {
            slot_gen: 1,
            group: 0,
            block: 1,
            spans: vec![PushSpan {
                offset: 0,
                address: 1000,
                length: 4096,
            }],
        }];
        assert!(reader
            .push(
                (1, 1, 1),
                &addr,
                "s",
                Duration::from_millis(50),
                items.clone()
            )
            .is_err());
        assert_eq!(
            reader.push((1, 1, 1), &addr, "s", Duration::from_millis(50), items),
            Ok(())
        );
        driver.join().unwrap();

        let slots = Slots::new(1, 1, Vec::new(), Duration::from_secs(300));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (sw, cw) = (slots.clone(), cancelled.clone());
        let w = thread::spawn(move || {
            sw.take(Instant::now() + Duration::from_secs(30), &cw)
                .is_none()
        });
        thread::yield_now();
        cancelled.store(true, Ordering::Release);
        slots.wake_all();
        assert!(w.join().unwrap());
    }

    #[test]
    fn bounded_slots_ignore_stale_guards_after_a_hung_or_failed_transfer() {
        let bound = Duration::from_secs(1);
        let slots = Slots::new(1, 1, vec![0], bound);
        let claim = Instant::now();
        let old = slots.try_take().unwrap();
        assert!(old.set_cutoff(Some(claim)));
        slots
            .pool
            .lock()
            .reap(claim + bound - Duration::from_nanos(1));
        assert!(slots.try_take().is_none());
        slots.pool.lock().reap(claim + bound);
        let new = slots.try_take().unwrap();
        assert!(!old.set_cutoff(None));
        old.quarantine();
        assert_eq!(slots.free_count(), 0);
        new.quarantine();
        assert!(!slots.has_available_slots());
        slots.pool.lock().reap(Instant::now() + bound);
        assert_eq!(slots.free_count(), 1);
    }

    #[test]
    fn slot_guard_leaks_on_panic_and_returns_normally() {
        let slots = Slots::new(2, 1, vec![0, 1], Duration::from_secs(300));
        {
            let guard = slots.try_take().unwrap();
            assert_eq!(slots.free_count(), 1);
            let _ = guard.index();
        }
        assert_eq!(slots.free_count(), 2);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = slots.try_take().unwrap();
            assert_eq!(slots.free_count(), 1);
            panic!("simulated panic with in-flight DMA");
        }));
        assert!(panicked.is_err());
        assert_eq!(slots.free_count(), 1);
    }

    #[test]
    fn worker_survives_writer_panic_leaks_slot_and_serves_next_push() {
        use std::{path::PathBuf, sync::atomic::AtomicUsize};
        use ts_disk::{Backend, DiskFile, ExecutorConfig, Memory};
        use ts_l3::{GroupLayout, HostLayout};

        const BLOCK: usize = 4096;
        const TOTAL_SLOTS: usize = MAX_PUSH_WORKERS + 1;

        struct TempDisk(PathBuf);
        impl Drop for TempDisk {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let temp = TempDisk(dir.join(format!(
            "ts-push-panic-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        )));
        let disk_file = DiskFile::create(&temp.0, (2 * BLOCK) as u64).unwrap();
        let ring = Arc::new(Memory::map(TOTAL_SLOTS * BLOCK).unwrap());
        let mut seed_mem = Memory::map(BLOCK).unwrap();
        seed_mem.write_at(0, &[0xAB; BLOCK]);

        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[
                    (ring.address(), ring.size()),
                    (seed_mem.address(), seed_mem.size()),
                ],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: seed_mem.address(),
                        len: BLOCK,
                    }],
                },
                move |r| {
                    let _ = tx.send(r.outcome);
                },
            )
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));

        struct PanicNWriter {
            remaining_panics: std::sync::atomic::AtomicIsize,
            ok_writes: AtomicUsize,
        }
        impl PageWriter for PanicNWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                if self.remaining_panics.fetch_sub(1, Ordering::SeqCst) > 0 {
                    panic!("simulated writer panic");
                }
                self.ok_writes.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let writer = Arc::new(PanicNWriter {
            remaining_panics: std::sync::atomic::AtomicIsize::new(MAX_PUSH_WORKERS as isize),
            ok_writes: AtomicUsize::new(0),
        });
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 11).unwrap();
        holder
            .serve_bounded(
                PushSource {
                    executor,
                    disk_layout: HostLayout {
                        groups: vec![GroupLayout {
                            packing: 1,
                            block_bytes: BLOCK,
                            shard_count: 1,
                        }],
                        lcm_block_bytes: BLOCK,
                        num_lcm_blocks: 2,
                        owner_rank: 0,
                        tp_rank: 0,
                    },
                    writer: writer.clone(),
                    ring,
                    slot_bytes: BLOCK,
                    pack_slots: 0,
                    read_ahead: 24,
                    verifier: None,
                },
                Duration::from_secs(5),
            )
            .unwrap();
        let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 12).unwrap();
        holder.activate_offer(1, 1, 1, &pinned_slots());
        let one = vec![PushItem {
            slot_gen: 1,
            group: 0,
            block: 1,
            spans: vec![PushSpan {
                offset: 0,
                address: 100_000,
                length: BLOCK as u64,
            }],
        }];

        for i in 0..MAX_PUSH_WORKERS {
            assert!(reader
                .push(
                    (1, 1, 1),
                    holder.name(),
                    &format!("p{i}"),
                    Duration::from_secs(5),
                    one.clone()
                )
                .is_err());
        }
        assert_eq!(holder.push_ring_slot_counts(), Some((1, TOTAL_SLOTS)));
        assert_eq!(
            reader.push(
                (1, 1, 1),
                holder.name(),
                "survivor",
                Duration::from_secs(5),
                one
            ),
            Ok(())
        );
        assert_eq!(writer.ok_writes.load(Ordering::SeqCst), 1);
        assert_eq!(holder.push_ring_slot_counts(), Some((1, TOTAL_SLOTS)));
    }

    #[test]
    fn slots_give_back_wakes_live_waiter_when_sibling_cancelled() {
        let slots = Slots::new(1, 1, vec![0], Duration::from_secs(300));
        let held = slots.try_take().expect("initial single slot");

        let cancelled = Arc::new(AtomicBool::new(false));
        let live_cancel = Arc::new(AtomicBool::new(false));
        let deadline = Instant::now() + Duration::from_secs(5);

        let mut cancelled_handles = Vec::new();
        for _ in 0..8 {
            let s = slots.clone();
            let c = cancelled.clone();
            cancelled_handles.push(thread::spawn(move || s.take(deadline, &c).is_some()));
        }
        let s_live = slots.clone();
        let c_live = live_cancel.clone();
        let live_handle = thread::spawn(move || {
            let start = Instant::now();
            let got = s_live.take(deadline, &c_live);
            (got.is_some(), start.elapsed())
        });

        thread::sleep(Duration::from_millis(40));
        cancelled.store(true, Ordering::Release);
        drop(held);

        let (live_got, elapsed) = live_handle.join().unwrap();
        assert!(
            live_got,
            "live waiter must acquire the returned slot despite cancelled siblings"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "live waiter should wake immediately on give_back, took {elapsed:?}"
        );
        for h in cancelled_handles {
            assert!(!h.join().unwrap());
        }
        assert_eq!(slots.free_count(), 1);
    }

    #[test]
    fn push_many_parallel_complete_clean_abort_and_unknown_retirement() {
        use std::{path::PathBuf, sync::atomic::AtomicUsize};
        use ts_disk::{Backend, DiskFile, ExecutorConfig, Memory};
        use ts_l3::{GroupLayout, HostLayout};

        const BLOCK: usize = 4096;
        struct TempDisk(PathBuf);
        impl Drop for TempDisk {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        struct TestWriter {
            ring: Arc<Memory>,
            fail: AtomicBool,
            panic_next: AtomicBool,
            written: Mutex<Vec<(u64, Vec<u8>)>>,
            hold: (std::sync::Mutex<bool>, std::sync::Condvar),
            entered: AtomicUsize,
        }
        impl PageWriter for TestWriter {
            fn write(&self, _: &str, spans: &Spans) -> Result<(), String> {
                self.entered.fetch_add(1, Ordering::SeqCst);
                let held = self.hold.0.lock().unwrap();
                let _held = self.hold.1.wait_while(held, |b| *b).unwrap();
                if self.panic_next.swap(false, Ordering::SeqCst) {
                    panic!("simulated push_many writer panic");
                }
                if self.fail.load(Ordering::Acquire) {
                    return Err("simulated RDMA write failure".into());
                }
                for ((&src, &dst), &len) in spans
                    .sources
                    .iter()
                    .zip(&spans.destinations)
                    .zip(&spans.lengths)
                {
                    let mut buf = vec![0u8; len as usize];
                    self.ring
                        .read_at(src as usize - self.ring.address(), &mut buf);
                    self.written.lock().push((dst, buf));
                }
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let spawn_holder = |tag: &str, fill: u8, inc: u64| {
            let temp = TempDisk(dir.join(format!(
                "ts-push-many-{tag}-{}-{}.bin",
                std::process::id(),
                profile::now_ns()
            )));
            let disk_file = DiskFile::create(&temp.0, (2 * BLOCK) as u64).unwrap();
            let ring = Arc::new(Memory::map(4 * BLOCK).unwrap());
            let mut seed = Memory::map(BLOCK).unwrap();
            seed.write_at(0, &vec![fill; BLOCK]);
            let executor = Arc::new(
                ts_disk::Executor::start(
                    disk_file,
                    &[(ring.address(), ring.size()), (seed.address(), seed.size())],
                    ExecutorConfig {
                        backend: Backend::Psync,
                        queue_depth: 2,
                        write_queue_depth: 1,
                        max_io_bytes: 1 << 20,
                        write_bytes_per_second: 1 << 30,
                    },
                )
                .unwrap(),
            );
            let (tx, rx) = mpsc::channel();
            executor
                .submit(
                    Job {
                        direction: Direction::Write,
                        ios: vec![Io {
                            file_offset: 0,
                            address: seed.address(),
                            len: BLOCK,
                        }],
                    },
                    move |r| {
                        let _ = tx.send(r.outcome);
                    },
                )
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));
            let writer = Arc::new(TestWriter {
                ring: ring.clone(),
                fail: AtomicBool::new(false),
                panic_next: AtomicBool::new(false),
                written: Mutex::new(Vec::new()),
                hold: (std::sync::Mutex::new(false), std::sync::Condvar::new()),
                entered: AtomicUsize::new(0),
            });
            let ep = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", inc).unwrap();
            ep.serve_bounded(
                PushSource {
                    executor,
                    disk_layout: HostLayout {
                        groups: vec![GroupLayout {
                            packing: 1,
                            block_bytes: BLOCK,
                            shard_count: 1,
                        }],
                        lcm_block_bytes: BLOCK,
                        num_lcm_blocks: 2,
                        owner_rank: 0,
                        tp_rank: 0,
                    },
                    writer: writer.clone(),
                    ring,
                    slot_bytes: BLOCK,
                    pack_slots: 0,
                    read_ahead: 24,
                    verifier: None,
                },
                Duration::from_secs(5),
            )
            .unwrap();
            (ep, writer, temp)
        };

        let (h1, w1, _t1) = spawn_holder("h1", 0x11, 101);
        let (h2, w2, _t2) = spawn_holder("h2", 0x22, 102);
        let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 103).unwrap();
        h1.activate_offer(101, 1, 1, &pinned_slots());
        h2.activate_offer(102, 1, 1, &pinned_slots());
        let target = |ep: &PushEndpoint, block: i32, dst: u64| PushTarget {
            endpoint: ep.name().to_owned(),
            session: "reader-sess".into(),
            holder_incarnation: if ep.name() == h1.name() { 101 } else { 102 },
            holder_epoch: 1,
            offer_id: 1,
            items: vec![PushItem {
                slot_gen: 1,
                group: 0,
                block,
                spans: vec![PushSpan {
                    offset: 16,
                    address: dst,
                    length: 64,
                }],
            }],
        };

        // 1. Parallel multi-holder fan-out succeeds and delivers both holders' bytes.
        let sealed = AtomicBool::new(false);
        let out = reader.push_many(
            vec![target(&h1, 1, 1000), target(&h2, 1, 2000)],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert_eq!(out, PushOutcome::Complete);
        assert_eq!(w1.written.lock().as_slice(), &[(1000, vec![0x11; 64])]);
        assert_eq!(w2.written.lock().as_slice(), &[(2000, vec![0x22; 64])]);

        // 2. Clean holder refusal (invalid block id) -> Aborted (not Unknown).
        let out = reader.push_many(
            vec![target(&h1, 99, 1000)],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(matches!(out, PushOutcome::Aborted(_)), "got {out:?}");

        // 3. Sealing while one holder is paused cancels cleanly -> Aborted.
        *w1.hold.0.lock().unwrap() = true;
        w1.entered.store(0, Ordering::SeqCst);
        let sealed_cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let handle = scope.spawn(|| {
                reader.push_many(
                    vec![target(&h1, 1, 3000)],
                    Duration::from_secs(5),
                    Instant::now() + Duration::from_secs(10),
                    &sealed_cancel,
                )
            });
            let wait = Instant::now();
            while w1.entered.load(Ordering::Acquire) < 1 {
                assert!(wait.elapsed() < Duration::from_secs(5));
                thread::sleep(Duration::from_millis(2));
            }
            sealed_cancel.store(true, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(40));
            *w1.hold.0.lock().unwrap() = false;
            w1.hold.1.notify_all();
            let res = handle.join().unwrap();
            assert!(matches!(res, PushOutcome::Aborted(_)), "got {res:?}");
        });
        assert_eq!(h1.push_ring_slot_counts(), Some((4, 4)));

        // 4. RDMA write error -> Unknown retirement (not Aborted).
        w1.fail.store(true, Ordering::Release);
        let out = reader.push_many(
            vec![target(&h1, 1, 4000), target(&h2, 1, 5000)],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(matches!(out, PushOutcome::Unknown(_)), "got {out:?}");
        w1.fail.store(false, Ordering::Release);

        // 5. Writer panic -> Unknown retirement and slot leaked safely.
        w2.panic_next.store(true, Ordering::SeqCst);
        let out = reader.push_many(
            vec![target(&h2, 1, 6000)],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(matches!(out, PushOutcome::Unknown(_)), "got {out:?}");
        assert_eq!(h2.push_ring_slot_counts(), Some((3, 4)));

        // 6. Holder active-offer whitelist & drain-aware cancel_offer.
        let mut offer_target = target(&h1, 1, 7000);
        offer_target.holder_incarnation = 101;
        offer_target.offer_id = 77;
        let entered_before_unauth = w1.entered.load(Ordering::Acquire);
        let unauth_res = reader.push_many(
            vec![offer_target.clone()],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(
            matches!(unauth_res, PushOutcome::Aborted(_)),
            "got {unauth_res:?}"
        );
        assert_eq!(w1.entered.load(Ordering::Acquire), entered_before_unauth);

        h1.activate_offer(101, 1, 77, &pinned_slots());
        let mut wrong_inc_target = offer_target.clone();
        wrong_inc_target.holder_incarnation = 999;
        let wrong_inc_res = reader.push_many(
            vec![wrong_inc_target],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(
            matches!(wrong_inc_res, PushOutcome::Unknown(_)),
            "got {wrong_inc_res:?}"
        );
        assert_eq!(w1.entered.load(Ordering::Acquire), entered_before_unauth);

        *w1.hold.0.lock().unwrap() = true;
        w1.entered.store(0, Ordering::SeqCst);
        std::thread::scope(|scope| {
            let t = offer_target.clone();
            let handle = scope.spawn(|| {
                reader.push_many(
                    vec![t],
                    Duration::from_secs(5),
                    Instant::now() + Duration::from_secs(10),
                    &sealed,
                )
            });
            let wait = Instant::now();
            while w1.entered.load(Ordering::Acquire) < 1 {
                assert!(wait.elapsed() < Duration::from_secs(5));
                thread::sleep(Duration::from_millis(2));
            }
            assert!(!h1.cancel_offer(101, 1, 77));
            *w1.hold.0.lock().unwrap() = false;
            w1.hold.1.notify_all();
            let res = handle.join().unwrap();
            assert!(matches!(res, PushOutcome::Aborted(_)), "got {res:?}");
        });
        assert!(h1.cancel_offer(101, 1, 77));
        let entered_before_late = w1.entered.load(Ordering::Acquire);
        let late_res = reader.push_many(
            vec![offer_target],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            &sealed,
        );
        assert!(
            matches!(late_res, PushOutcome::Aborted(_)),
            "got {late_res:?}"
        );
        assert_eq!(w1.entered.load(Ordering::Acquire), entered_before_late);
    }

    #[test]
    fn background_cancel_retry_signals_freeze_early_and_recovers_on_late_ack() {
        for (late_unknown, expect_unknown) in [(false, false), (true, true)] {
            let (in_tx, in_rx) = mpsc::channel::<Vec<Bytes>>();
            let fake_holder = Sockets::start_at("127.0.0.1", 0, in_tx).unwrap();
            let fake_ep = format!("127.0.0.1:{}", fake_holder.port());
            let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 200).unwrap();
            reader.set_cancel_timing_for_test(
                Duration::from_millis(40),
                Duration::from_millis(25),
                Duration::from_millis(50),
                Duration::from_secs(10),
            );
            let sealed = Arc::new(AtomicBool::new(false));
            let cancelling = Arc::new(AtomicBool::new(false));
            let (done_tx, done_rx) = mpsc::channel();
            reader.start_push_many(
                vec![PushTarget {
                    endpoint: fake_ep,
                    session: "s".into(),
                    holder_incarnation: 99,
                    holder_epoch: 1,
                    offer_id: 9,
                    items: vec![PushItem {
                        slot_gen: 1,
                        group: 0,
                        block: 1,
                        spans: vec![PushSpan {
                            offset: 0,
                            address: 1024,
                            length: 64,
                        }],
                    }],
                }],
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(10),
                sealed.clone(),
                cancelling.clone(),
                Box::new(move |outcome| {
                    let _ = done_tx.send(outcome);
                }),
            );
            let frames = in_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let Some(Message::Push {
                job,
                offer,
                reply_to,
                ..
            }) = Message::decode(&frames)
            else {
                panic!("expected Push");
            };
            assert_eq!(offer, (99, 1, 9));

            sealed.store(true, Ordering::SeqCst);
            let mut cancels_seen = 0usize;
            let start = Instant::now();
            while cancels_seen < 3 || !cancelling.load(Ordering::Acquire) {
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "timed out waiting for cancel retries (seen={cancels_seen}, cancelling={})",
                    cancelling.load(Ordering::Acquire)
                );
                if let Ok(cf) = in_rx.recv_timeout(Duration::from_millis(20)) {
                    if matches!(Message::decode(&cf), Some(Message::CancelEpoch { job: j, incarnation: 99, .. }) if j == job)
                    {
                        cancels_seen += 1;
                    }
                }
            }
            assert!(done_rx.try_recv().is_err());

            let reply = if late_unknown {
                Message::Unknown { job }
            } else {
                Message::Cancelled { job }
            };
            send(&fake_holder, &reply_to, &reply);
            let outcome = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            if expect_unknown {
                assert!(
                    matches!(outcome, PushOutcome::Unknown(_)),
                    "got {outcome:?}"
                );
            } else {
                assert!(
                    matches!(outcome, PushOutcome::Aborted(_)),
                    "got {outcome:?}"
                );
            }
        }
    }

    #[test]
    fn background_cancel_retry_gives_up_as_unknown_after_budget() {
        let (in_tx, in_rx) = mpsc::channel::<Vec<Bytes>>();
        let fake_holder = Sockets::start_at("127.0.0.1", 0, in_tx).unwrap();
        let fake_ep = format!("127.0.0.1:{}", fake_holder.port());
        let reader = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 201).unwrap();
        reader.set_cancel_timing_for_test(
            Duration::from_millis(20),
            Duration::from_millis(20),
            Duration::from_millis(40),
            Duration::from_millis(120),
        );
        let sealed = Arc::new(AtomicBool::new(false));
        let cancelling = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = mpsc::channel();
        reader.start_push_many(
            vec![PushTarget {
                endpoint: fake_ep,
                session: "s".into(),
                holder_incarnation: 55,
                holder_epoch: 1,
                offer_id: 11,
                items: vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 1024,
                        length: 64,
                    }],
                }],
            }],
            Duration::from_secs(5),
            Instant::now() + Duration::from_secs(10),
            sealed.clone(),
            cancelling.clone(),
            Box::new(move |outcome| {
                let _ = done_tx.send(outcome);
            }),
        );
        let _push_frames = in_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        sealed.store(true, Ordering::SeqCst);
        let outcome = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            matches!(outcome, PushOutcome::Unknown(_)),
            "expected Unknown once cancel retry budget expires, got {outcome:?}"
        );
        assert!(cancelling.load(Ordering::Acquire));

        // Sub-microsecond push budget must abort cleanly rather than send budget_us=0.
        let (zero_tx, zero_rx) = mpsc::channel();
        reader.start_push_many(
            vec![PushTarget {
                endpoint: format!("127.0.0.1:{}", fake_holder.port()),
                session: "s".into(),
                holder_incarnation: 55,
                holder_epoch: 1,
                offer_id: 12,
                items: vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 1024,
                        length: 64,
                    }],
                }],
            }],
            Duration::from_nanos(500),
            Instant::now() + Duration::from_secs(10),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            Box::new(move |outcome| {
                let _ = zero_tx.send(outcome);
            }),
        );
        let zero_out = zero_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            matches!(zero_out, PushOutcome::Aborted(_)),
            "sub-microsecond budget must abort, got {zero_out:?}"
        );
    }

    #[test]
    fn duplicate_inflight_push_is_silent_unknown_stays_unknown_and_queued_cancel_evicts_immediately(
    ) {
        use std::{path::PathBuf, sync::atomic::AtomicUsize};
        use ts_disk::{Backend, DiskFile, ExecutorConfig, Memory};
        use ts_l3::{GroupLayout, HostLayout};

        let mut fenced = FencedJobs::default();
        let overflowed = JobKey {
            reply_to: "10.0.0.9:7200".into(),
            job: (7u64 << 32) | 999,
        };
        fenced.record_unknown_overflow(overflowed.clone());
        assert!(fenced.is_unknown_overflowed());
        assert!(fenced.may_be_unknown(&overflowed));
        fenced.insert_overflow_cancelled(overflowed.clone());
        assert!(fenced.contains(&overflowed));
        assert!(
            fenced.may_be_unknown(&overflowed),
            "overflow_cancelled key must remain unknown on repeat cancel"
        );
        let fresh_same_reader = JobKey {
            reply_to: "10.0.0.9:7200".into(),
            job: (7u64 << 32) | 1000,
        };
        assert!(!fenced.may_be_unknown(&fresh_same_reader));
        let fresh_other_inc = JobKey {
            reply_to: "10.0.0.9:7200".into(),
            job: (8u64 << 32) | 1,
        };
        let fresh_other_reader = JobKey {
            reply_to: "10.0.0.10:7200".into(),
            job: (7u64 << 32) | 1,
        };
        assert!(!fenced.may_be_unknown(&fresh_other_inc));
        assert!(!fenced.may_be_unknown(&fresh_other_reader));
        fenced.insert(fresh_same_reader.clone(), false);
        assert!(fenced.contains(&fresh_same_reader) && !fenced.may_be_unknown(&fresh_same_reader));

        const BLOCK: usize = 4096;
        struct TempDisk(PathBuf);
        impl Drop for TempDisk {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let temp = TempDisk(dir.join(format!(
            "ts-push-audit-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        )));
        let disk_file = DiskFile::create(&temp.0, (2 * BLOCK) as u64).unwrap();
        let ring = Arc::new(Memory::map(BLOCK).unwrap()); // 1 slot -> 1 worker
        let mut seed = Memory::map(BLOCK).unwrap();
        seed.write_at(0, &[0x5A; BLOCK]);
        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[(ring.address(), ring.size()), (seed.address(), seed.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (tx, rx) = mpsc::channel();
        executor
            .submit(
                Job {
                    direction: Direction::Write,
                    ios: vec![Io {
                        file_offset: 0,
                        address: seed.address(),
                        len: BLOCK,
                    }],
                },
                move |r| {
                    let _ = tx.send(r.outcome);
                },
            )
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), Ok(()));

        struct HoldWriter {
            hold: (std::sync::Mutex<bool>, std::sync::Condvar),
            fail: AtomicBool,
            entered: AtomicUsize,
        }
        impl PageWriter for HoldWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.entered.fetch_add(1, Ordering::SeqCst);
                let held = self.hold.0.lock().unwrap();
                let _held = self.hold.1.wait_while(held, |b| *b).unwrap();
                if self.fail.load(Ordering::Acquire) {
                    return Err("forced write fault".into());
                }
                Ok(())
            }
        }
        let writer = Arc::new(HoldWriter {
            hold: (std::sync::Mutex::new(true), std::sync::Condvar::new()),
            fail: AtomicBool::new(false),
            entered: AtomicUsize::new(0),
        });
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 301).unwrap();
        holder
            .serve_bounded(
                PushSource {
                    executor,
                    disk_layout: HostLayout {
                        groups: vec![GroupLayout {
                            packing: 1,
                            block_bytes: BLOCK,
                            shard_count: 1,
                        }],
                        lcm_block_bytes: BLOCK,
                        num_lcm_blocks: 2,
                        owner_rank: 0,
                        tp_rank: 0,
                    },
                    writer: writer.clone(),
                    ring,
                    slot_bytes: BLOCK,
                    pack_slots: 0,
                    read_ahead: 24,
                    verifier: None,
                },
                Duration::from_secs(5),
            )
            .unwrap();
        holder.activate_offer(500, 1, 1, &pinned_slots());
        holder.activate_offer(500, 1, 2, &pinned_slots());

        let (rtx, rrx) = mpsc::channel::<Vec<Bytes>>();
        let raw_reader = Sockets::start_at("127.0.0.1", 0, rtx).unwrap();
        let reply_ep = format!("127.0.0.1:{}", raw_reader.port());
        let (h_host, h_port) = split_endpoint(holder.name()).unwrap();
        let items = vec![PushItem {
            slot_gen: 1,
            group: 0,
            block: 1,
            spans: vec![PushSpan {
                offset: 0,
                address: 2048,
                length: 64,
            }],
        }];

        let p1 = Message::Push {
            job: 1,
            offer: (500, 1, 1),
            reply_to: reply_ep.clone(),
            session: "s".into(),
            budget_us: 10_000_000,
            items: items.clone(),
        };
        raw_reader.send(h_host, h_port, p1.frames()).unwrap();
        let wait = Instant::now();
        while writer.entered.load(Ordering::Acquire) < 1 {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }

        raw_reader.send(h_host, h_port, p1.frames()).unwrap();
        assert!(
            rrx.recv_timeout(Duration::from_millis(120)).is_err(),
            "duplicate in-flight Push must not send any premature reply"
        );

        let p2 = Message::Push {
            job: 2,
            offer: (500, 1, 2),
            reply_to: reply_ep.clone(),
            session: "s".into(),
            budget_us: 10_000_000,
            items: items.clone(),
        };
        raw_reader.send(h_host, h_port, p2.frames()).unwrap();
        let wait_q = Instant::now();
        while holder.active_push_jobs() < 2 {
            assert!(wait_q.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            holder.cancel_offer(500, 1, 2),
            "queued-only offer must drain immediately without waiting behind blocked worker"
        );
        let msg2 = Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert_eq!(msg2, Some(Message::Done { job: 2, ok: false }));

        writer.fail.store(true, Ordering::Release);
        *writer.hold.0.lock().unwrap() = false;
        writer.hold.1.notify_all();
        let msg1 = Message::decode(&rrx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert_eq!(msg1, Some(Message::Unknown { job: 1 }));

        assert!(!holder.can_serve_disk());
        raw_reader.send(h_host, h_port, p1.frames()).unwrap();
        let replay = Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert_eq!(replay, Some(Message::Unknown { job: 1 }));
        drop(holder);

        let ring2 = Arc::new(Memory::map(2 * BLOCK).unwrap());
        let temp2 = TempDisk(dir.join(format!(
            "ts-push-audit2-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        )));
        let disk_file2 = DiskFile::create(&temp2.0, (2 * BLOCK) as u64).unwrap();
        let executor2 = Arc::new(
            ts_disk::Executor::start(
                disk_file2,
                &[
                    (ring2.address(), ring2.size()),
                    (seed.address(), seed.size()),
                ],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 302).unwrap();
        holder
            .serve(PushSource {
                pack_slots: 0,
                read_ahead: 24,
                verifier: None,
                executor: executor2,
                disk_layout: HostLayout {
                    groups: vec![GroupLayout {
                        packing: 1,
                        block_bytes: BLOCK,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: BLOCK,
                    num_lcm_blocks: 2,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                writer: writer.clone(),
                ring: ring2,
                slot_bytes: BLOCK,
            })
            .unwrap();
        let (h_host, h_port) = split_endpoint(holder.name()).unwrap();
        let _keep_temp2 = temp2;

        raw_reader
            .send(h_host, h_port, vec![Bytes::from_static(b"p"), Bytes::new()])
            .unwrap();
        assert!(matches!(
            rrx.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert_eq!(CANCEL_RETRY_BUDGET, Duration::from_secs(60));

        assert!(holder.can_serve_disk());
        let ovf_job = (42u64 << 32) | 10;
        holder.force_unknown_overflow_for_test(&reply_ep, ovf_job);
        assert!(!holder.can_serve_disk());
        holder.activate_offer(500, 1, 3, &pinned_slots());

        let replay_ovf = Message::Push {
            job: ovf_job,
            offer: (500, 1, 3),
            reply_to: reply_ep.clone(),
            session: "s".into(),
            budget_us: 10_000_000,
            items: items.clone(),
        };
        raw_reader
            .send(h_host, h_port, replay_ovf.frames())
            .unwrap();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Unknown { job: ovf_job })
        );
        let cancel_ovf = Message::Cancel {
            job: ovf_job,
            reply_to: reply_ep.clone(),
        };
        raw_reader
            .send(h_host, h_port, cancel_ovf.frames())
            .unwrap();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Unknown { job: ovf_job })
        );

        let fresh_job = (42u64 << 32) | 11;
        let fresh_push = Message::Push {
            job: fresh_job,
            offer: (500, 1, 3),
            reply_to: reply_ep.clone(),
            session: "s".into(),
            budget_us: 10_000_000,
            items: items.clone(),
        };
        raw_reader
            .send(h_host, h_port, fresh_push.frames())
            .unwrap();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Done {
                job: fresh_job,
                ok: false
            })
        );
        let cancel_fresh = Message::Cancel {
            job: fresh_job,
            reply_to: reply_ep.clone(),
        };
        raw_reader
            .send(h_host, h_port, cancel_fresh.frames())
            .unwrap();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Cancelled { job: fresh_job })
        );

        let (other_tx, other_rx) = mpsc::channel::<Vec<Bytes>>();
        let other_reader = Sockets::start_at("127.0.0.1", 0, other_tx).unwrap();
        let other_ep = format!("127.0.0.1:{}", other_reader.port());
        let other_push = Message::Push {
            job: (42u64 << 32) | 1,
            offer: (500, 1, 3),
            reply_to: other_ep,
            session: "s".into(),
            budget_us: 10_000_000,
            items,
        };
        other_reader
            .send(h_host, h_port, other_push.frames())
            .unwrap();
        assert_eq!(
            Message::decode(&other_rx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Done {
                job: (42u64 << 32) | 1,
                ok: false
            })
        );
    }

    #[test]
    fn upgrading_clean_fence_to_unknown_preserves_full_clean_window() {
        let mut fenced = FencedJobs::default();
        let key = |job: u64| JobKey {
            reply_to: "10.0.0.1:7200".into(),
            job,
        };
        for j in 0..(MAX_FENCED_JOBS as u64) {
            fenced.insert(key(j), false);
            fenced.insert(key(j), true);
        }
        assert_eq!(fenced.clean.len(), 0);
        let base = MAX_FENCED_JOBS as u64;
        for j in base..(base + MAX_FENCED_JOBS as u64) {
            fenced.insert(key(j), false);
        }
        assert_eq!(fenced.clean.len(), MAX_FENCED_JOBS);
        assert!(fenced.contains(&key(base)));
        assert!(!fenced.may_be_unknown(&key(base)));
        assert!(fenced.contains(&key(base + MAX_FENCED_JOBS as u64 - 1)));
        assert!(fenced.order.len() <= MAX_FENCED_JOBS * 2);
    }

    #[test]
    fn legacy_p_peer_cancel_stays_cancelled_even_after_hwm_overflow() {
        let mut fenced = FencedJobs::default();
        for j in 0..(MAX_UNKNOWN_FENCED_JOBS as u64) {
            fenced.insert(
                JobKey {
                    reply_to: "10.0.0.1:7200".into(),
                    job: j,
                },
                true,
            );
        }
        for inc in 1..=(MAX_UNKNOWN_HWM_PEERS as u32 + 1) {
            fenced.insert(
                JobKey {
                    reply_to: "10.0.0.1:7200".into(),
                    job: (u64::from(inc) << 32) | 5,
                },
                true,
            );
        }
        assert!(fenced.is_unknown_overflowed());
        assert!(fenced.hwm_overflowed);

        assert!(fenced.may_be_unknown(&JobKey {
            reply_to: "10.0.0.1:7200".into(),
            job: (u64::from(MAX_UNKNOWN_HWM_PEERS as u32 + 10) << 32) | 1,
        }));
        assert!(!fenced.may_be_unknown(&JobKey {
            reply_to: "10.0.0.99:7200".into(),
            job: (9u64 << 32) | 1,
        }));

        for peer in 0..(MAX_UNKNOWN_FENCED_JOBS as u64) {
            fenced.note_v2_peer(&format!("10.1.{}.{}:7200", peer >> 8, peer & 0xff));
        }
        assert!(fenced.v2_peers_overflowed);
        assert!(fenced.may_be_unknown(&JobKey {
            reply_to: "10.0.0.99:7200".into(),
            job: (9u64 << 32) | 1,
        }));
    }

    #[test]
    fn delayed_push_past_offer_accept_window_is_rejected_and_exec_deadline_is_capped() {
        use std::path::PathBuf;
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig};

        assert!(
            OFFER_PUSH_ACCEPT_WINDOW >= super::super::v1::SUBMIT_WINDOW,
            "offer push acceptance window must cover SUBMIT_WINDOW"
        );
        assert!(
            OFFER_PUSH_DEADLINE > OFFER_PUSH_ACCEPT_WINDOW,
            "holder absolute push deadline must strictly precede reader cancel retry budget expiry"
        );
        const BLOCK: usize = 4096;
        struct TempDisk(PathBuf);
        impl Drop for TempDisk {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let temp = TempDisk(dir.join(format!(
            "ts-push-offer-win-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        )));
        let disk_file = DiskFile::create(&temp.0, (2 * BLOCK) as u64).unwrap();
        let ring = Arc::new(Memory::map(BLOCK).unwrap());
        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );

        struct CountingWriter {
            calls: AtomicUsize,
            delay: Duration,
        }
        impl PageWriter for CountingWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if !self.delay.is_zero() {
                    thread::sleep(self.delay);
                }
                Ok(())
            }
        }
        let writer = Arc::new(CountingWriter {
            calls: AtomicUsize::new(0),
            delay: Duration::from_millis(60),
        });
        let make_source = || PushSource {
            pack_slots: 0,
            read_ahead: 24,
            verifier: None,
            executor: executor.clone(),
            disk_layout: HostLayout {
                groups: vec![ts_l3::GroupLayout {
                    packing: 1,
                    block_bytes: BLOCK,
                    shard_count: 1,
                }],
                lcm_block_bytes: BLOCK,
                num_lcm_blocks: 2,
                owner_rank: 0,
                tp_rank: 0,
            },
            writer: writer.clone(),
            ring: ring.clone(),
            slot_bytes: BLOCK,
        };
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 302).unwrap();
        holder
            .serve_with_offer_windows(
                make_source(),
                Duration::from_millis(80),
                Duration::from_millis(120),
            )
            .unwrap();

        let (rtx, rrx) = mpsc::channel::<Vec<Bytes>>();
        let raw_reader = Sockets::start_at("127.0.0.1", 0, rtx).unwrap();
        let reply_ep = format!("127.0.0.1:{}", raw_reader.port());
        let (h_host, h_port) = split_endpoint(holder.name()).unwrap();
        let make_items = |n: usize| -> Vec<PushItem> {
            (0..n)
                .map(|_| PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 2048,
                        length: 64,
                    }],
                })
                .collect()
        };

        holder.activate_offer(600, 1, 10, &pinned_slots());
        thread::sleep(Duration::from_millis(110));
        let late_push = Message::Push {
            job: 10,
            offer: (600, 1, 10),
            reply_to: reply_ep.clone(),
            session: "s".into(),
            budget_us: 10_000_000,
            items: make_items(1),
        };
        raw_reader.send(h_host, h_port, late_push.frames()).unwrap();
        let reply = Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert_eq!(reply, Some(Message::Done { job: 10, ok: false }));
        assert_eq!(
            writer.calls.load(Ordering::SeqCst),
            0,
            "stalled-TCP Push arriving past offer accept window must not execute any RDMA write"
        );

        drop(holder);
        let holder = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 303).unwrap();
        let (h_host, h_port) = split_endpoint(holder.name()).unwrap();
        holder
            .serve_with_offer_windows(
                make_source(),
                Duration::from_secs(10),
                Duration::from_millis(120),
            )
            .unwrap();
        holder.activate_offer(600, 2, 11, &pinned_slots());
        let started = Instant::now();
        let capped_push = Message::Push {
            job: 11,
            offer: (600, 2, 11),
            reply_to: reply_ep,
            session: "s".into(),
            budget_us: 10_000_000,
            items: make_items(20),
        };
        raw_reader
            .send(h_host, h_port, capped_push.frames())
            .unwrap();
        let reply2 = Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert_eq!(reply2, Some(Message::Done { job: 11, ok: false }));
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "offer_push_deadline must cap execution well below the 10s wire budget (elapsed {:?})",
            started.elapsed()
        );
        let calls = writer.calls.load(Ordering::SeqCst);
        assert!(
            (1..20).contains(&calls),
            "capped push must start writing (>= 1) then stop before all 20 blocks once offer_push_deadline elapses (got {calls})"
        );
    }

    #[test]
    fn degraded_holder_fences_duplicate_until_writer_retires() {
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct GatedWriter {
            entered: mpsc::Sender<()>,
            resume: Mutex<mpsc::Receiver<()>>,
        }
        impl PageWriter for GatedWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.entered.send(()).unwrap();
                self.resume
                    .lock()
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|error| error.to_string())
            }
        }

        let path = std::env::temp_dir().join(format!("ts-push-retire-{}.bin", std::process::id()));
        let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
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
        let (entered, writing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let holder = Holder::new(PushSource {
            pack_slots: 0,
            read_ahead: 1,
            verifier: None,
            executor: executor.clone(),
            disk_layout: HostLayout {
                groups: vec![ts_l3::GroupLayout {
                    packing: 1,
                    block_bytes: ALIGNMENT,
                    shard_count: 1,
                }],
                lcm_block_bytes: ALIGNMENT,
                num_lcm_blocks: 1,
                owner_rank: 0,
                tp_rank: 0,
            },
            ring,
            slot_bytes: ALIGNMENT,
            writer: Arc::new(GatedWriter {
                entered,
                resume: Mutex::new(resume),
            }),
        })
        .unwrap();
        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        holder.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        let enqueue = |job| {
            holder.enqueue(
                Arc::downgrade(&sockets),
                JobKey {
                    reply_to: format!("127.0.0.1:{}", reader.port()),
                    job,
                },
                offer,
                "peer".into(),
                Duration::from_secs(10),
                vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 0x10000,
                        length: 256,
                    }],
                }],
            );
        };
        let reply = || Message::decode(&replies.recv_timeout(Duration::from_secs(5)).unwrap());

        enqueue(1);
        writing.recv_timeout(Duration::from_secs(5)).unwrap();
        executor.degrade();
        enqueue(1);
        enqueue(2);
        let new_job = reply();
        let while_blocked = replies.try_recv();
        release.send(()).unwrap();
        let retired = reply();
        holder.shutdown();

        assert_eq!(new_job, Some(Message::Done { job: 2, ok: false }));
        assert_eq!(while_blocked, Err(mpsc::TryRecvError::Empty));
        assert_eq!(retired, Some(Message::Done { job: 1, ok: true }));
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
    }

    #[test]
    fn shutdown_keeps_active_push_visible_to_dispatcher() {
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct GatedWriter {
            entered: mpsc::Sender<()>,
            resume: Mutex<mpsc::Receiver<()>>,
        }
        impl PageWriter for GatedWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.entered.send(()).unwrap();
                self.resume
                    .lock()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
                Err("write retirement unavailable".into())
            }
        }

        let path = std::env::temp_dir().join(format!("ts-push-detach-{}.bin", std::process::id()));
        let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        std::fs::remove_file(path).unwrap();
        let ring = Arc::new(Memory::map(ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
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
        let (entered, writing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let endpoint = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 1).unwrap();
        endpoint
            .serve(PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor: executor.clone(),
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: ALIGNMENT,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: ALIGNMENT,
                    num_lcm_blocks: 1,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                ring,
                slot_bytes: ALIGNMENT,
                writer: Arc::new(GatedWriter {
                    entered,
                    resume: Mutex::new(resume),
                }),
            })
            .unwrap();
        let holder = endpoint.holder.lock().clone().unwrap();
        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let reply_to = format!("127.0.0.1:{}", reader.port());
        let (host, port) = split_endpoint(endpoint.name()).unwrap();
        let send_frame = |message: Message| reader.send(host, port, message.frames()).unwrap();
        let offer = (1, 1, 1);
        endpoint.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        let push = |job| {
            send_frame(Message::Push {
                job,
                offer,
                reply_to: reply_to.clone(),
                session: "peer".into(),
                budget_us: 10_000_000,
                items: vec![PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 0x10000,
                        length: 256,
                    }],
                }],
            })
        };
        let reply = || Message::decode(&replies.recv_timeout(Duration::from_secs(5)).unwrap());
        let check_fence = |fresh_job| {
            push(1);
            send_frame(Message::Cancel {
                job: 1,
                reply_to: reply_to.clone(),
            });
            push(fresh_job);
            assert_eq!(
                reply(),
                Some(Message::Done {
                    job: fresh_job,
                    ok: false
                })
            );
        };

        push(1);
        writing.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::scope(|scope| {
            let exit_gate = holder.exited.lock();
            let shutdown = scope.spawn(|| endpoint.shutdown_holder(Duration::ZERO));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !holder.state.shutting_down.load(Ordering::Acquire) {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            check_fence(2);
            drop(exit_gate);
            shutdown.join().unwrap();
        });
        assert!(holder.workers.lock().is_empty());
        check_fence(3);
        release.send(()).unwrap();
        assert_eq!(reply(), Some(Message::Unknown { job: 1 }));
        assert_eq!(reply(), Some(Message::Unknown { job: 1 }));
        push(1);
        send_frame(Message::Cancel {
            job: 1,
            reply_to: reply_to.clone(),
        });
        assert_eq!(reply(), Some(Message::Unknown { job: 1 }));
        assert_eq!(reply(), Some(Message::Unknown { job: 1 }));
        drop(endpoint);
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn second_serve_preserves_the_active_holder() {
        struct Writer;
        impl PageWriter for Writer {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                Ok(())
            }
        }

        let path = std::env::temp_dir().join(format!("ts-push-serve-{}.bin", std::process::id()));
        let file = ts_disk::DiskFile::create(&path, ts_disk::ALIGNMENT as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ts_disk::ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
                ts_disk::ExecutorConfig {
                    backend: ts_disk::Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ts_disk::ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let source = || PushSource {
            pack_slots: 0,
            read_ahead: 1,
            verifier: None,
            executor: executor.clone(),
            disk_layout: HostLayout {
                groups: vec![ts_l3::GroupLayout {
                    packing: 1,
                    block_bytes: ts_disk::ALIGNMENT,
                    shard_count: 1,
                }],
                lcm_block_bytes: ts_disk::ALIGNMENT,
                num_lcm_blocks: 1,
                owner_rank: 0,
                tp_rank: 0,
            },
            ring: ring.clone(),
            slot_bytes: ts_disk::ALIGNMENT,
            writer: Arc::new(Writer),
        };
        let endpoint = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 1).unwrap();
        endpoint.serve(source()).unwrap();
        let active = endpoint.holder.lock().as_ref().unwrap().clone();
        assert!(
            matches!(endpoint.serve(source()), Err(PushError::Settings(message))
            if message == "push endpoint is already serving")
        );
        assert!(Arc::ptr_eq(
            &active,
            endpoint.holder.lock().as_ref().unwrap()
        ));
        assert!(endpoint.can_serve_disk());
        drop(endpoint);
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn degraded_holder_shutdown_quarantines_a_read_waiting_for_completion() {
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig};

        struct CountWrites(Arc<AtomicUsize>);
        impl PageWriter for CountWrites {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
        let writes = Arc::new(AtomicUsize::new(0));
        let path =
            std::env::temp_dir().join(format!("ts-push-shutdown-{}.bin", std::process::id()));
        let file = DiskFile::create(&path, ts_disk::ALIGNMENT as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ts_disk::ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 1,
                    write_queue_depth: 1,
                    max_io_bytes: ts_disk::ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (registered, reading) = mpsc::channel();
        let (entered_callback, completing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let holder = Holder::new_with_offer_windows(
            PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor: executor.clone(),
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: ts_disk::ALIGNMENT,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: ts_disk::ALIGNMENT,
                    num_lcm_blocks: 1,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                ring,
                slot_bytes: ts_disk::ALIGNMENT,
                writer: Arc::new(CountWrites(writes.clone())),
            },
            OFFER_PUSH_ACCEPT_WINDOW,
            OFFER_PUSH_DEADLINE,
            Some(Arc::new(ReadCompletionGate {
                registered,
                entered_callback,
                resume: Mutex::new(resume),
            })),
        )
        .unwrap();
        let offer = (1, 1, 1);
        holder.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        holder.enqueue(
            Weak::new(),
            JobKey {
                reply_to: "reader".into(),
                job: 1,
            },
            offer,
            "peer".into(),
            Duration::from_secs(10),
            vec![PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0x10000,
                    length: 256,
                }],
            }],
        );
        reading.recv_timeout(Duration::from_secs(5)).unwrap();
        completing.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(holder.state.slots.free_count(), 0);
        executor.degrade();
        assert!(!executor.broken());
        let start = Instant::now();
        holder.shutdown_with_budget(Duration::from_millis(25));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(holder.state.slots.free_count(), 0);
        let worker_exit = holder.exited.lock().recv_timeout(Duration::from_secs(5));
        assert!(matches!(
            worker_exit,
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected)
        ));
        let slots = holder.state.slots.clone();
        slots.pool.lock().reap(Instant::now() + slots.bound);
        assert_eq!(slots.free_count(), 0);
        assert!(!slots.has_available_slots());
        let ring = Arc::downgrade(&holder.state.source.ring);
        drop(holder);
        // While the read callback has not confirmed retirement, the ring stays mapped.
        assert!(ring.upgrade().is_some());
        release.send(()).unwrap();
        executor.close(Duration::from_secs(5)).unwrap();
        // Once the executor confirms retirement, both the staging slot and ring are reclaimed.
        assert_eq!(slots.free_count(), 1);
        assert!(slots.has_available_slots());
        assert!(ring.upgrade().is_none());
        assert_eq!(writes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn cancel_offer_waits_for_inflight_disk_read_retirement() {
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct CountWrites(Arc<AtomicUsize>);
        impl PageWriter for CountWrites {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-cancel-read-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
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
        let writes = Arc::new(AtomicUsize::new(0));
        let (registered, reading) = mpsc::channel();
        let (entered_callback, completing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let holder = Holder::new_with_offer_windows(
            PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor: executor.clone(),
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: ALIGNMENT,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: ALIGNMENT,
                    num_lcm_blocks: 1,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                ring,
                slot_bytes: ALIGNMENT,
                writer: Arc::new(CountWrites(writes.clone())),
            },
            OFFER_PUSH_ACCEPT_WINDOW,
            OFFER_PUSH_DEADLINE,
            Some(Arc::new(ReadCompletionGate {
                registered,
                entered_callback,
                resume: Mutex::new(resume),
            })),
        )
        .unwrap();

        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        holder.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        holder.enqueue(
            Arc::downgrade(&sockets),
            JobKey {
                reply_to: format!("127.0.0.1:{}", reader.port()),
                job: 1,
            },
            offer,
            "peer".into(),
            Duration::from_secs(10),
            vec![PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0x10000,
                    length: 256,
                }],
            }],
        );

        reading.recv_timeout(Duration::from_secs(5)).unwrap();
        completing.recv_timeout(Duration::from_secs(5)).unwrap();

        // While the Disk read callback has not retired, cancel_offer must keep
        // returning false and the job must remain registered in `running`,
        // while the terminal Done reply goes out immediately once writes == 0.
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));
        let reply = Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(reply, Some(Message::Done { job: 1, ok: false }));
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));
        assert_eq!(holder.state.running.lock().len(), 1);

        // Once the read callback completes, the worker drains promptly without
        // starting an RDMA write or sending a duplicate reply, and cancel_offer
        // reports drained.
        release.send(()).unwrap();
        let wait = Instant::now();
        while !holder.cancel_offer(offer.0, offer.1, offer.2) {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(holder.state.running.lock().is_empty());
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(writes.load(Ordering::Relaxed), 0);

        holder.shutdown();
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn reader_cancel_replies_immediately_while_inflight_disk_read_keeps_pin_held() {
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct CountWrites(Arc<AtomicUsize>);
        impl PageWriter for CountWrites {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-reader-cancel-read-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let file = DiskFile::create(&path, ALIGNMENT as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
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
        let writes = Arc::new(AtomicUsize::new(0));
        let (registered, reading) = mpsc::channel();
        let (entered_callback, completing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let holder = Holder::new_with_offer_windows(
            PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor: executor.clone(),
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: ALIGNMENT,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: ALIGNMENT,
                    num_lcm_blocks: 1,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                ring,
                slot_bytes: ALIGNMENT,
                writer: Arc::new(CountWrites(writes.clone())),
            },
            OFFER_PUSH_ACCEPT_WINDOW,
            OFFER_PUSH_DEADLINE,
            Some(Arc::new(ReadCompletionGate {
                registered,
                entered_callback,
                resume: Mutex::new(resume),
            })),
        )
        .unwrap();

        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        let key = JobKey {
            reply_to: format!("127.0.0.1:{}", reader.port()),
            job: 1,
        };
        holder.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        holder.enqueue(
            Arc::downgrade(&sockets),
            key.clone(),
            offer,
            "peer".into(),
            Duration::from_secs(10),
            vec![PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0x10000,
                    length: 256,
                }],
            }],
        );

        reading.recv_timeout(Duration::from_secs(5)).unwrap();
        completing.recv_timeout(Duration::from_secs(5)).unwrap();

        // Reader CANCEL arrives while the Disk read is still held and no RDMA
        // writes are in flight: both the terminal Done reply and Cancelled ACK
        // must arrive immediately without waiting for the slow Disk read, while
        // the job stays in `running` so `cancel_offer()` continues protecting
        // the source Disk pin.
        holder.cancel(&sockets, key.clone());
        let done_reply =
            Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(done_reply, Some(Message::Done { job: 1, ok: false }));
        let cancel_reply =
            Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(cancel_reply, Some(Message::Cancelled { job: 1 }));
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));
        assert_eq!(holder.state.running.lock().len(), 1);

        // A retried CANCEL while the Disk read is still draining is also
        // answered immediately.
        holder.cancel(&sockets, key);
        let retry_reply =
            Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(retry_reply, Some(Message::Cancelled { job: 1 }));
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));

        // Once the in-flight Disk read retires, `JobGuard` drops without
        // repeating `Done`, and `cancel_offer()` reports drained.
        release.send(()).unwrap();
        let wait = Instant::now();
        while !holder.cancel_offer(offer.0, offer.1, offer.2) {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(holder.state.running.lock().is_empty());
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(writes.load(Ordering::Relaxed), 0);

        holder.shutdown();
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn read_failure_drains_other_inflight_disk_reads_before_retiring_job() {
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct CountWrites(Arc<AtomicUsize>);
        impl PageWriter for CountWrites {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
        struct FailBlockOneHoldBlockTwo {
            block2_entered: mpsc::Sender<()>,
            block2_entered_rx: Mutex<mpsc::Receiver<()>>,
            block1_failed: mpsc::Sender<()>,
            release_block2: Mutex<mpsc::Receiver<()>>,
        }
        impl SubchunkVerifier for FailBlockOneHoldBlockTwo {
            fn verify(
                &self,
                _shard: u32,
                slot_id: i32,
                _slot_gen: u64,
                _subchunk_idx: u64,
                _subchunk_offset: u64,
                _data: &[u8],
            ) -> Result<(), PushError> {
                if slot_id == 2 {
                    let _ = self.block2_entered.send(());
                    self.release_block2
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .expect("block 2 release");
                    Ok(())
                } else {
                    self.block2_entered_rx
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .expect("block 2 entered");
                    let _ = self.block1_failed.send(());
                    Err(PushError::Seal("injected block 1 failure".into()))
                }
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-read-fail-drain-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let file = DiskFile::create(&path, (2 * ALIGNMENT) as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(2 * ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let writes = Arc::new(AtomicUsize::new(0));
        let (block2_entered, block2_entered_rx) = mpsc::channel();
        let (block1_failed, block1_failed_rx) = mpsc::channel();
        let (release_block2_tx, release_block2) = mpsc::channel();
        let holder = Holder::new(PushSource {
            pack_slots: 0,
            read_ahead: 2,
            verifier: Some(Arc::new(FailBlockOneHoldBlockTwo {
                block2_entered,
                block2_entered_rx: Mutex::new(block2_entered_rx),
                block1_failed,
                release_block2: Mutex::new(release_block2),
            })),
            executor: executor.clone(),
            disk_layout: HostLayout {
                groups: vec![ts_l3::GroupLayout {
                    packing: 1,
                    block_bytes: ALIGNMENT,
                    shard_count: 1,
                }],
                lcm_block_bytes: ALIGNMENT,
                num_lcm_blocks: 2,
                owner_rank: 0,
                tp_rank: 0,
            },
            ring,
            slot_bytes: ALIGNMENT,
            writer: Arc::new(CountWrites(writes.clone())),
        })
        .unwrap();

        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        let two_blocks = vec![
            PeerPageView {
                group_id: 0,
                slot: 0,
                tier: PeerTier::Disk,
                block_id: 1,
                slot_gen: 1,
            },
            PeerPageView {
                group_id: 0,
                slot: 1,
                tier: PeerTier::Disk,
                block_id: 2,
                slot_gen: 1,
            },
        ];
        holder.activate_offer(offer.0, offer.1, offer.2, &two_blocks);
        holder.enqueue(
            Arc::downgrade(&sockets),
            JobKey {
                reply_to: format!("127.0.0.1:{}", reader.port()),
                job: 1,
            },
            offer,
            "peer".into(),
            Duration::from_secs(10),
            vec![
                PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 1,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 0x10000,
                        length: 256,
                    }],
                },
                PushItem {
                    slot_gen: 1,
                    group: 0,
                    block: 2,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 0x20000,
                        length: 256,
                    }],
                },
            ],
        );

        // Wait until block 1 fails while block 2's read callback is still held:
        // the terminal Done{ok: false} reply must arrive immediately without
        // waiting for block 2, while `running` and `cancel_offer()` stay active
        // until block 2's Disk read drains.
        block1_failed_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let reply = Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(reply, Some(Message::Done { job: 1, ok: false }));
        assert_eq!(holder.state.running.lock().len(), 1);
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));

        // Releasing block 2 lets the second read retire and the job finish
        // cleanly without sending a duplicate reply.
        release_block2_tx.send(()).unwrap();
        let wait = Instant::now();
        while !holder.cancel_offer(offer.0, offer.1, offer.2) {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(holder.state.running.lock().is_empty());
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(writes.load(Ordering::Relaxed), 0);

        holder.shutdown();
        executor.close(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn broken_executor_exits_push_job_without_deadlocking_on_inflight_read() {
        use ts_disk::{Backend, Direction, DiskFile, ExecutorConfig, Io, Job, ALIGNMENT};

        struct NoopWriter;
        impl PageWriter for NoopWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-broken-exec-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let file = DiskFile::create(&path, (2 * ALIGNMENT) as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(ALIGNMENT).unwrap());
        let scratch = Memory::map(ALIGNMENT).unwrap();
        let executor = Arc::new(
            Executor::start(
                file,
                &[
                    (ring.address(), ring.size()),
                    (scratch.address(), scratch.size()),
                ],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let (registered, reading) = mpsc::channel();
        let (entered_callback, completing) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let holder = Holder::new_with_offer_windows(
            PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor: executor.clone(),
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: ALIGNMENT,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: ALIGNMENT,
                    num_lcm_blocks: 1,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                ring,
                slot_bytes: ALIGNMENT,
                writer: Arc::new(NoopWriter),
            },
            OFFER_PUSH_ACCEPT_WINDOW,
            OFFER_PUSH_DEADLINE,
            Some(Arc::new(ReadCompletionGate {
                registered,
                entered_callback,
                resume: Mutex::new(resume),
            })),
        )
        .unwrap();

        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        holder.activate_offer(offer.0, offer.1, offer.2, &pinned_slots());
        holder.enqueue(
            Arc::downgrade(&sockets),
            JobKey {
                reply_to: format!("127.0.0.1:{}", reader.port()),
                job: 1,
            },
            offer,
            "peer".into(),
            Duration::from_secs(10),
            vec![PushItem {
                slot_gen: 1,
                group: 0,
                block: 1,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0x10000,
                    length: 256,
                }],
            }],
        );

        reading.recv_timeout(Duration::from_secs(5)).unwrap();
        completing.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));
        let reply = Message::decode(&replies.recv_timeout(Duration::from_secs(5)).unwrap());
        assert_eq!(reply, Some(Message::Done { job: 1, ok: false }));
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));

        // Break the executor on its second worker while the push read callback
        // remains blocked on `resume`.
        executor
            .submit(
                Job {
                    direction: Direction::Read,
                    ios: vec![Io {
                        file_offset: ALIGNMENT as u64,
                        address: scratch.address(),
                        len: ALIGNMENT,
                    }],
                },
                |_| panic!("injected disk executor breakdown"),
            )
            .unwrap();
        let wait_broken = Instant::now();
        while !executor.broken() {
            assert!(wait_broken.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(1));
        }

        // Even though the push read callback never fired, the job must exit
        // promptly instead of deadlocking on a broken executor, without
        // repeating the terminal reply.
        let wait = Instant::now();
        while !holder.cancel_offer(offer.0, offer.1, offer.2) {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert!(holder.state.running.lock().is_empty());
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));

        release.send(()).unwrap();
        holder.shutdown();
        let _ = executor.close(Duration::from_secs(5));
    }

    #[test]
    fn cancel_with_ready_chunk_and_inflight_read_drains_without_deadlock() {
        use std::sync::atomic::AtomicUsize;
        use ts_disk::{Backend, DiskFile, ExecutorConfig, ALIGNMENT};

        struct SingleDepthGatedWriter {
            writes: Arc<AtomicUsize>,
            entered: mpsc::Sender<()>,
            resume: Mutex<mpsc::Receiver<()>>,
        }
        impl PageWriter for SingleDepthGatedWriter {
            fn write_depth(&self) -> NonZeroUsize {
                NonZeroUsize::MIN
            }
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                let _ = self.entered.send(());
                self.resume
                    .lock()
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|e| e.to_string())
            }
        }
        struct HoldBlockThree {
            write_entered: Mutex<mpsc::Receiver<()>>,
            block2_done: mpsc::Sender<()>,
            block3_entered: mpsc::Sender<()>,
            release_block3: Mutex<mpsc::Receiver<()>>,
        }
        impl SubchunkVerifier for HoldBlockThree {
            fn verify(
                &self,
                _shard: u32,
                slot_id: i32,
                _slot_gen: u64,
                _subchunk_idx: u64,
                _subchunk_offset: u64,
                _data: &[u8],
            ) -> Result<(), PushError> {
                if slot_id == 2 {
                    self.write_entered
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .expect("block 1 write entered");
                    let _ = self.block2_done.send(());
                } else if slot_id == 3 {
                    let _ = self.block3_entered.send(());
                    self.release_block3
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .expect("block 3 release");
                }
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-ready-drain-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let file = DiskFile::create(&path, (3 * ALIGNMENT) as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(3 * ALIGNMENT).unwrap());
        let executor = Arc::new(
            Executor::start(
                file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 3,
                    write_queue_depth: 1,
                    max_io_bytes: ALIGNMENT,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let writes = Arc::new(AtomicUsize::new(0));
        let (write_entered_tx, write_entered) = mpsc::channel();
        let (release_write_tx, release_write) = mpsc::channel();
        let (block2_done_tx, block2_done) = mpsc::channel();
        let (block3_entered_tx, block3_entered) = mpsc::channel();
        let (release_block3_tx, release_block3) = mpsc::channel();
        let holder = Holder::new(PushSource {
            pack_slots: 0,
            read_ahead: 3,
            verifier: Some(Arc::new(HoldBlockThree {
                write_entered: Mutex::new(write_entered),
                block2_done: block2_done_tx,
                block3_entered: block3_entered_tx,
                release_block3: Mutex::new(release_block3),
            })),
            executor: executor.clone(),
            disk_layout: HostLayout {
                groups: vec![ts_l3::GroupLayout {
                    packing: 1,
                    block_bytes: ALIGNMENT,
                    shard_count: 1,
                }],
                lcm_block_bytes: ALIGNMENT,
                num_lcm_blocks: 3,
                owner_rank: 0,
                tp_rank: 0,
            },
            ring,
            slot_bytes: ALIGNMENT,
            writer: Arc::new(SingleDepthGatedWriter {
                writes: writes.clone(),
                entered: write_entered_tx,
                resume: Mutex::new(release_write),
            }),
        })
        .unwrap();

        let (received, replies) = mpsc::channel();
        let reader = Sockets::start_at("127.0.0.1", 0, received).unwrap();
        let (unused, _requests) = mpsc::channel();
        let sockets = Arc::new(Sockets::start_at("127.0.0.1", 0, unused).unwrap());
        let offer = (1, 1, 1);
        let three_blocks: Vec<_> = (1..=3)
            .map(|block_id| PeerPageView {
                group_id: 0,
                slot: block_id - 1,
                tier: PeerTier::Disk,
                block_id,
                slot_gen: 1,
            })
            .collect();
        holder.activate_offer(offer.0, offer.1, offer.2, &three_blocks);
        holder.enqueue(
            Arc::downgrade(&sockets),
            JobKey {
                reply_to: format!("127.0.0.1:{}", reader.port()),
                job: 1,
            },
            offer,
            "peer".into(),
            Duration::from_secs(10),
            (1..=3)
                .map(|block| PushItem {
                    slot_gen: 1,
                    group: 0,
                    block,
                    spans: vec![PushSpan {
                        offset: 0,
                        address: 0x10000 * block as u64,
                        length: 256,
                    }],
                })
                .collect(),
        );

        // Wait until block 1 is writing (filling write_depth=1), block 2 has
        // completed its read (queued in `ready`), and block 3 is still reading.
        block2_done.recv_timeout(Duration::from_secs(5)).unwrap();
        block3_entered.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::sleep(SEAL_POLL_INTERVAL * 2);

        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
        release_write_tx.send(()).unwrap();
        // Write 1 finished and ready block 2 was dropped: the terminal reply
        // arrives immediately, while read 3 keeps `cancel_offer()` active.
        let reply = Message::decode(&replies.recv_timeout(Duration::from_millis(500)).unwrap());
        assert_eq!(reply, Some(Message::Done { job: 1, ok: false }));
        assert!(!holder.cancel_offer(offer.0, offer.1, offer.2));

        // Releasing read 3 drains cleanly without deadlocking on ready block 2
        // or duplicating the terminal reply.
        release_block3_tx.send(()).unwrap();
        let wait = Instant::now();
        while !holder.cancel_offer(offer.0, offer.1, offer.2) {
            assert!(wait.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(replies.try_recv(), Err(mpsc::TryRecvError::Empty));
        assert_eq!(writes.load(Ordering::SeqCst), 1);

        holder.shutdown();
        executor.close(Duration::from_secs(5)).unwrap();
    }

    fn holder_with_failing_writer(slot_bytes: usize, num_slots: usize, bound: Duration) -> Holder {
        use ts_disk::{Backend, DiskFile, ExecutorConfig};

        struct FailingWriter;
        impl PageWriter for FailingWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                Err("transport write fault".into())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-write-err-{}-{}-{}.bin",
            std::process::id(),
            num_slots,
            profile::now_ns()
        ));
        let disk_file = DiskFile::create(&path, 8192).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(slot_bytes * num_slots).unwrap());
        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 2,
                    write_queue_depth: 1,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );
        let holder = Holder::with_bound(
            PushSource {
                pack_slots: 0,
                read_ahead: 1,
                verifier: None,
                executor,
                disk_layout: HostLayout {
                    groups: vec![ts_l3::GroupLayout {
                        packing: 1,
                        block_bytes: 4096,
                        shard_count: 1,
                    }],
                    lcm_block_bytes: 4096,
                    num_lcm_blocks: 2,
                    owner_rank: 0,
                    tp_rank: 0,
                },
                writer: Arc::new(FailingWriter),
                ring,
                slot_bytes,
            },
            OFFER_PUSH_ACCEPT_WINDOW,
            OFFER_PUSH_DEADLINE,
            bound,
        )
        .unwrap();
        holder.activate_offer(1, 1, 1, &pinned_slots());
        holder
    }

    fn staging_ring_after_failed_write(
        bound: Duration,
        budget: Duration,
    ) -> (Weak<Memory>, Duration, Instant) {
        let holder = holder_with_failing_writer(ts_disk::ALIGNMENT, 1, bound);
        let items = [PushItem {
            slot_gen: 1,
            group: 0,
            block: 1,
            spans: vec![PushSpan {
                offset: 0,
                address: 0x10_000,
                length: 256,
            }],
        }];
        assert_eq!(
            holder.state.run(
                "peer",
                Instant::now() + Duration::from_secs(5),
                &items,
                &Running::new(Some((1, 1, 1))),
                None,
            ),
            RunOutcome::UnknownRetirement
        );
        let ring = Arc::downgrade(&holder.state.source.ring);
        let (until, permanent) = holder.state.slots.pending_retirement(Instant::now());
        assert!(!permanent);
        let until = until.expect("the failed write leaves a retirement fence");
        let start = Instant::now();
        holder.shutdown_with_budget(budget);
        let elapsed = start.elapsed();
        drop(holder);
        (ring, elapsed, until)
    }

    #[test]
    fn shutdown_retains_the_staging_ring_when_transport_retirement_outlasts_its_budget() {
        let (ring, elapsed, _) =
            staging_ring_after_failed_write(Duration::from_secs(300), Duration::from_millis(500));
        assert!(
            elapsed < Duration::from_millis(100),
            "shutdown took {elapsed:?}"
        );
        assert!(ring.upgrade().is_some());
    }

    #[test]
    fn shutdown_releases_the_staging_ring_after_transport_retirement() {
        let (ring, elapsed, until) =
            staging_ring_after_failed_write(Duration::from_millis(80), Duration::from_secs(1));
        assert!(
            elapsed >= Duration::from_millis(60),
            "shutdown took {elapsed:?}"
        );
        assert!(Instant::now() >= until);
        assert!(ring.upgrade().is_none());
    }

    #[test]
    fn stuck_write_workers_withdraw_disk_availability_while_retaining_buffers() {
        use std::sync::{atomic::AtomicUsize, Condvar as StdCondvar, Mutex as StdMutex};
        use ts_disk::{Backend, DiskFile, ExecutorConfig};

        const BLOCK: usize = ts_disk::ALIGNMENT;
        const SLOTS: usize = 2;

        struct BlockingWriter {
            entered: AtomicUsize,
            hold: (StdMutex<bool>, StdCondvar),
        }

        impl PageWriter for BlockingWriter {
            fn write(&self, _: &str, _: &Spans) -> Result<(), String> {
                self.entered.fetch_add(1, Ordering::AcqRel);
                let mut held = self.hold.0.lock().unwrap();
                while *held {
                    held = self.hold.1.wait(held).unwrap();
                }
                Ok(())
            }
        }

        let dir = std::env::var_os("TS_DISK_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!(
            "ts-push-stuck-writes-{}-{}.bin",
            std::process::id(),
            profile::now_ns()
        ));
        let disk_file = DiskFile::create(&path, (SLOTS * BLOCK) as u64).unwrap();
        std::fs::remove_file(&path).unwrap();
        let ring = Arc::new(Memory::map(SLOTS * BLOCK).unwrap());
        let executor = Arc::new(
            ts_disk::Executor::start(
                disk_file,
                &[(ring.address(), ring.size())],
                ExecutorConfig {
                    backend: Backend::Psync,
                    queue_depth: 4,
                    write_queue_depth: 2,
                    max_io_bytes: 1 << 20,
                    write_bytes_per_second: 1 << 30,
                },
            )
            .unwrap(),
        );

        let writer = Arc::new(BlockingWriter {
            entered: AtomicUsize::new(0),
            hold: (StdMutex::new(true), StdCondvar::new()),
        });
        let endpoint = PushEndpoint::bind("127.0.0.1", 0, "127.0.0.1", 701).unwrap();
        endpoint
            .serve_with_offer_windows(
                PushSource {
                    pack_slots: 0,
                    read_ahead: SLOTS,
                    verifier: None,
                    executor: executor.clone(),
                    disk_layout: HostLayout {
                        groups: vec![ts_l3::GroupLayout {
                            packing: 1,
                            block_bytes: BLOCK,
                            shard_count: 1,
                        }],
                        lcm_block_bytes: BLOCK,
                        num_lcm_blocks: SLOTS,
                        owner_rank: 0,
                        tp_rank: 0,
                    },
                    writer: writer.clone(),
                    ring,
                    slot_bytes: BLOCK,
                },
                Duration::from_secs(5),
                Duration::from_millis(80),
            )
            .unwrap();

        let pinned_two: Vec<PeerPageView> = (1..=SLOTS as i32)
            .map(|block_id| PeerPageView {
                group_id: 0,
                slot: block_id - 1,
                tier: PeerTier::Disk,
                block_id,
                slot_gen: 1,
            })
            .collect();
        endpoint.activate_offer(600, 1, 1, &pinned_two);
        endpoint.activate_offer(600, 1, 2, &pinned_two[..1]);
        assert!(endpoint.can_serve_disk());
        assert!(PagePusher::can_serve_disk(&endpoint));

        let (rtx, rrx) = mpsc::channel();
        let raw_reader = Arc::new(Sockets::start_at("127.0.0.1", 0, rtx).unwrap());
        let reply_ep = format!("127.0.0.1:{}", raw_reader.port());
        let (h_host, h_port) = split_endpoint(endpoint.name()).unwrap();

        let stuck_items: Vec<PushItem> = (1..=SLOTS as i32)
            .map(|block| PushItem {
                slot_gen: 1,
                group: 0,
                block,
                spans: vec![PushSpan {
                    offset: 0,
                    address: 0x10_000 + block as u64 * BLOCK as u64,
                    length: 256,
                }],
            })
            .collect();
        let push1 = Message::Push {
            job: 1,
            offer: (600, 1, 1),
            reply_to: reply_ep.clone(),
            session: "peer".into(),
            budget_us: 10_000_000,
            items: stuck_items.clone(),
        };
        raw_reader.send(h_host, h_port, push1.frames()).unwrap();

        let wait_enter = Instant::now();
        while writer.entered.load(Ordering::Acquire) < SLOTS {
            assert!(
                wait_enter.elapsed() < Duration::from_secs(5),
                "expected all {SLOTS} WRITE workers to enter write_with_retirement"
            );
            thread::sleep(Duration::from_millis(2));
        }

        let holder = endpoint.holder.lock().as_ref().unwrap().clone();
        // Once every WRITE worker is overdue past the push deadline, the holder
        // stops advertising Disk availability even though the slots have not
        // reached `lease.fence()` yet.
        let wait_withdraw = Instant::now();
        while endpoint.can_serve_disk() {
            assert!(
                wait_withdraw.elapsed() < Duration::from_secs(2),
                "holder kept advertising Disk after all WRITE workers became overdue"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!PagePusher::can_serve_disk(&endpoint));
        assert!(holder.state.slots.has_available_slots());
        // Leased staging buffers remain retained until DMA retirement is established.
        assert_eq!(holder.state.slots.free_count(), 0);

        // New push requests arriving while all WRITE workers are overdue are
        // rejected cleanly rather than queued behind stuck workers.
        let push2 = Message::Push {
            job: 2,
            offer: (600, 1, 2),
            reply_to: reply_ep,
            session: "peer".into(),
            budget_us: 10_000_000,
            items: stuck_items[..1].to_vec(),
        };
        raw_reader.send(h_host, h_port, push2.frames()).unwrap();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(2)).unwrap()),
            Some(Message::Done { job: 2, ok: false })
        );
        assert_eq!(holder.state.slots.free_count(), 0);

        // Release blocked WRITE workers for clean teardown and confirm buffers
        // are released only after DMA retirement completes.
        *writer.hold.0.lock().unwrap() = false;
        writer.hold.1.notify_all();
        assert_eq!(
            Message::decode(&rrx.recv_timeout(Duration::from_secs(5)).unwrap()),
            Some(Message::Done { job: 1, ok: false })
        );
        let wait_recover = Instant::now();
        while !endpoint.can_serve_disk() || holder.state.slots.free_count() != SLOTS {
            assert!(
                wait_recover.elapsed() < Duration::from_secs(2),
                "holder did not recover after WRITE workers retired"
            );
            thread::sleep(Duration::from_millis(2));
        }
        drop(holder);
        drop(endpoint);
        executor.close(Duration::from_secs(5)).unwrap();
    }
}

#[cfg(test)]
#[path = "push_tests.rs"]
mod streaming_tests;
