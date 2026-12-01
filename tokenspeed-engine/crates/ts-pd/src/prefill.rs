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

//! A Prefill rank's peer: Decode ranks register with it and pre-allocate
//! each request's pages; once the prompt's last chunk commits, a transfer
//! worker writes its KV and reports to every destination.
//!
//! Threads: one handles the control socket (registrations and
//! pre-allocations), a few run transfers, sharded by destination session so
//! one room's chunks stay ordered. The scheduling loop only registers
//! requests, records usage and polls; the forward thread hands over each
//! plan's remote decode and arms layerwise chunks ([`PrefillOutbox`]).
//!
//! Every route, manifest and copy is planned here, over the rank's cache
//! transfer contract ([`crate::layout`]).

use std::{
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque},
    ops::Range,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex, MutexGuard, RwLock, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use ts_collective::{Group, Mesh, Reduce};

use crate::{
    batch::{BatchRows, Staged},
    control::{stalled_drains, BootstrapInfo, Draining, PdError, PdEvent, TransferPeer},
    http,
    layout::{
        contract::Contract,
        copies::{Source, Transfer},
        manifest::{build_manifest, build_selection, validate_manifest, Manifest, Selection},
        registration::{
            plan_registration, PlannedRegistration, Preallocation, PrefillLayout, RegistrationInfo,
        },
    },
    status::{RoomTable, TransferPoll},
    wire::{self, StatusMessage},
    Copy, PeerConfig, StartError, Transport,
};

/// A request still bootstrapping this long after registration is reported.
/// Under deferred decode allocation a request is reported once it has
/// waited this long for what `PrefillPeer::log_stalls` names.
const BOOTSTRAP_STALL: Duration = Duration::from_secs(10);

/// How often an idle control-socket thread checks for shutdown.
const SOCKET_POLL: Duration = Duration::from_millis(100);

/// A Decode rank's planned registration with this rank.
#[derive(Debug, Clone, PartialEq)]
struct Registration {
    /// Where the Decode rank's control socket listens.
    endpoint: String,
    /// Its port.
    port: u16,
    /// The cache incarnation used by requests.
    cache_id: String,
    /// The Mooncake address used for writes, which can be reused.
    session_id: String,
    /// The Decode node's attention TP size.
    decode_tp_size: i64,
    /// The Decode rank's attention TP rank.
    decode_tp_rank: i64,
    /// Its arena base.
    arena_base: u64,
    /// Its contract, with its landing addresses.
    layout: Arc<Contract>,
    /// The route this rank planned to it.
    planned: Arc<PlannedRegistration>,
}

impl Registration {
    fn is_dummy(&self) -> bool {
        self.planned.is_dummy
    }
}

/// A replacement waits only for writers to the identities it supersedes.
/// Manifests stay queued until the registration can be applied.
#[derive(Clone)]
struct PendingRegistration {
    frames: Vec<Bytes>,
    cache_id: String,
    registration: Option<Registration>,
    /// Acknowledged by this id once installed; `None` from an older Decode
    /// rank that does not wait for an acknowledgment.
    id: Option<u64>,
}

impl PendingRegistration {
    fn conflicts(&self, other: &Self) -> bool {
        self.cache_id == other.cache_id
            || match (&self.registration, &other.registration) {
                (Some(a), Some(b)) => {
                    (a.endpoint == b.endpoint && a.port == b.port) || a.session_id == b.session_id
                }
                _ => false,
            }
    }
}

/// Layerwise streaming: each prefill chunk's KV goes out an interval of
/// producer steps at a time, as the forward writes it.
#[derive(Debug, Clone)]
pub struct Layerwise {
    /// The pinned host word the device updates with the last producer step
    /// whose KV landed (`StepCounter`).
    pub step_address: usize,
    /// The fields each producer step makes ready, in step order
    /// (`CacheProducerSchedule`).
    pub fields_by_step: Vec<Vec<String>>,
    /// Producer steps per transfer interval.
    pub interval: usize,
}

impl Layerwise {
    /// Each transfer interval's fields.
    fn interval_fields(&self) -> Vec<Option<BTreeSet<String>>> {
        let interval = self.interval.max(1);
        self.fields_by_step
            .chunks(interval)
            .map(|steps| Some(steps.iter().flatten().cloned().collect()))
            .collect()
    }
}

/// A Prefill rank's settings.
#[derive(Debug, Clone)]
pub struct PrefillConfig {
    /// What both roles share.
    pub peer: PeerConfig,
    /// What this rank plans its routes and copies with.
    pub layout: PrefillLayout,
    /// This rank in Decode's completion-tracking rank space.
    pub status_rank: i64,
    /// The bootstrap server's registration route.
    pub bootstrap_url: String,
    /// What this rank registers there, but its control port.
    pub bootstrap_payload: serde_json::Value,
    /// Destination allocation timeout, from registration under early
    /// allocation or from holding all prompt pages under deferred allocation.
    pub bootstrap_timeout: Duration,
    /// After a transfer to a session fails, its later transfers fail fast
    /// for this long; zero disables.
    pub failed_session_ttl: Duration,
    /// Transfer workers.
    pub transfer_workers: usize,
    /// Layerwise streaming, when on.
    pub layerwise: Option<Layerwise>,
}

/// One destination of a room.
#[derive(Debug, Clone)]
struct Destination {
    cache_id: String,
    /// Its manifest of the request's blocks; `None` from a rank this one
    /// only joins the status agreement with.
    manifest: Option<Arc<Manifest>>,
}

impl Destination {
    fn is_dummy(&self) -> bool {
        self.manifest.is_none()
    }
}

/// One destination of a full transfer that has been planned and awaits its
/// incast pacing slot before `write_copies`.
struct PreparedDestination {
    stagger: Duration,
    registration: Registration,
    copies: Vec<Copy>,
}

/// Remaining destinations of a full transfer deferred in the worker's delay
/// heap so waiting for an incast slot never head-of-line blocks other rooms.
struct PreparedFull {
    room: u64,
    enqueued_at: Instant,
    bootstrap_token: i64,
    spec_candidate_ids: Option<Vec<i32>>,
    /// Destinations still waiting to be written, sorted by `(stagger, decode_tp_rank)`.
    pending: VecDeque<PreparedDestination>,
    /// Destinations already written; reported together once `pending` drains.
    completed_registrations: Vec<Registration>,
}

/// Result of running one chunk step on a transfer worker.
enum TransferOutcome {
    Done,
    Deferred { deadline: Instant, chunk: Chunk },
}

/// Work for a transfer worker.
enum Chunk {
    /// A room's whole KV is written: send it.
    Full {
        room: u64,
        /// This rank's manifest of the request's blocks; `None` when every
        /// destination is a dummy.
        source: Option<Arc<Manifest>>,
        bootstrap_token: i64,
        spec_candidate_ids: Option<Vec<i32>>,
        /// When this rank's forward handed the room to the outbox; anchors
        /// per-destination incast deadlines across concurrent Prefill ranks.
        enqueued_at: Instant,
    },
    /// Continuation of a `Full` transfer whose next destination waited for an
    /// incast pacing deadline in the worker's non-blocking delay queue.
    PreparedFull(Box<PreparedFull>),
    /// Layerwise: one prefill chunk's KV, sent an interval at a time as the
    /// forward writes it; the last chunk then reports the room done, once
    /// its bootstrap payload arrived.
    Layerwise {
        room: u64,
        /// The blocks the chunk makes ready.
        selection: Arc<Selection>,
        /// The producer step each interval's KV is complete at.
        target_steps: Vec<u64>,
        final_window: Option<Range<i64>>,
    },
}

impl Chunk {
    /// The final queued token window and its block count across cache groups.
    fn final_transfer(&self) -> Option<(Range<i64>, usize)> {
        match self {
            Self::Full { source, .. } => {
                let source = source.as_ref()?;
                let pages = source
                    .groups
                    .iter()
                    .map(|group| group.block_ids.len())
                    .sum();
                Some((source.prefix_len..source.prompt_len, pages))
            }
            Self::PreparedFull(_) => None,
            Self::Layerwise {
                selection,
                final_window,
                ..
            } => {
                let window = final_window.clone()?;
                let pages = selection
                    .groups
                    .iter()
                    .map(|group| group.source_block_ids.len())
                    .sum();
                Some((window, pages))
            }
        }
    }

    fn room(&self) -> u64 {
        match self {
            Chunk::Full { room, .. } | Chunk::Layerwise { room, .. } => *room,
            Chunk::PreparedFull(prepared) => prepared.room,
        }
    }
}

/// Producer steps count modulo this (`StepCounter.COUNT_NUM_MAX`).
const STEP_COUNT_MAX: u64 = 1 << 62;

/// The counter at `current` is strictly past `target`, across the counter's
/// wrap: a step more than half the range ahead counts as behind.
fn step_ready(current: u64, target: u64) -> bool {
    target != current && (target + STEP_COUNT_MAX - current) % STEP_COUNT_MAX > STEP_COUNT_MAX / 2
}

/// The last landed producer step: a plain load of the data plane's pinned
/// host word, which the device updates asynchronously.
#[allow(unsafe_code)]
fn ready_step(address: usize) -> u64 {
    // SAFETY: `address` is the pinned host tensor the data plane allocated
    // for the engine's lifetime; an aligned 8-byte load of it is atomic.
    unsafe { std::ptr::read_volatile(address as *const i64) as u64 }
}

#[derive(Default)]
struct State {
    rooms: RoomTable,
    /// The rooms of the requests the scheduling loop tracks: a sleep may
    /// not release the cache while one may still send.
    tracked: HashSet<u64>,
    // Queued and executing jobs that can still read source pages.
    pending_chunks: HashMap<u64, usize>,
    /// A native write error does not establish a remote DMA fence. Such a
    /// room must never acknowledge cancellation and release its destinations.
    uncertain: HashSet<u64>,
    /// Cancelled room ids, retained until their associated cache identities
    /// retire. An empty set has not received a manifest yet: no TTL proves
    /// that a delayed manifest can no longer arrive. Failures/timeouts also
    /// add records: with a long-lived cache this metadata can grow without
    /// bound. See the cancellation contract in docs/design/event-loop.md.
    cancelled: HashMap<u64, HashSet<String>>,
    /// Reply only after this room's queued and executing jobs have retired.
    cancellation_replies: HashMap<(u64, String), (String, u16)>,
    /// The tracked requests' rooms, by request.
    rooms_by_rid: HashMap<String, u64>,
    /// Rooms no request here has claimed, since when: a Decode rank
    /// pre-allocated for one or announced it before (or without) its request
    /// registering here, or this rank failed one first (an EPD embedding
    /// timeout). One still unclaimed after the bootstrap timeout is dropped.
    unclaimed: HashMap<u64, Instant>,
    registrations: HashMap<String, Registration>,
    registration_gates: HashMap<String, Arc<RwLock<()>>>,
    pending_registrations: VecDeque<PendingRegistration>,
    pending_manifests: HashMap<String, Vec<Vec<Bytes>>>,
    /// Rejected or retired cache identities: their reply route. Never revive them.
    rejected: HashMap<String, (String, u16)>,
    destinations: HashMap<u64, Vec<Destination>>,
    failed_sessions: HashMap<String, Instant>,
    cached_tokens: HashMap<u64, i64>,
    bootstrap_logprobs: HashMap<u64, f64>,
    bootstrap_topk_rows: HashMap<u64, Vec<u8>>,
    /// Rooms whose KV streams layerwise.
    layerwise_rooms: HashSet<u64>,
    /// Layerwise rooms' bootstrap payloads, from their remote decode.
    prefill_metadata: HashMap<u64, (i64, Option<Vec<i32>>)>,
    /// Deferred decode allocation: the Decode sessions that announced
    /// each room. Together they are the request's destination.
    announced: HashMap<u64, BTreeSet<String>>,
    /// Deferred: the rooms whose request holds every page of its prompt
    /// (its last chunk went to the device), since when. The marks are local
    /// to this rank and time-based: the members of a replica would have to
    /// agree on them, and deferred allocation requires single-member
    /// replicas today.
    pages_held: HashMap<u64, Instant>,
    /// Start of the final handoff (layerwise writes may already be in flight).
    handoff_started: HashMap<u64, Instant>,
    /// Explicit bootstrap rejection or bootstrap timeout on this rank.
    handshake_failures: HashSet<u64>,
}

impl State {
    /// Take cancellation replies only after all writers retired with no
    /// uncertain native write. Failure notices alone never release D pages.
    #[allow(clippy::type_complexity)]
    fn take_cancellation_replies(&mut self) -> Vec<((u64, String), (String, u16))> {
        let ready: Vec<_> = self
            .cancellation_replies
            .keys()
            .filter(|(room, _)| {
                !self.pending_chunks.contains_key(room) && !self.uncertain.contains(room)
            })
            .cloned()
            .collect();
        ready
            .into_iter()
            .map(|key| {
                let route = self
                    .cancellation_replies
                    .remove(&key)
                    .expect("pending reply");
                (key, route)
            })
            .collect()
    }

    fn route_of(&self, cache_id: &str) -> Option<(String, u16)> {
        self.registrations
            .get(cache_id)
            .map(|registration| (registration.endpoint.clone(), registration.port))
            .or_else(|| {
                self.pending_registrations
                    .iter()
                    .find(|pending| pending.cache_id == cache_id)
                    .and_then(|pending| pending.registration.as_ref())
                    .map(|registration| (registration.endpoint.clone(), registration.port))
            })
            .or_else(|| self.rejected.get(cache_id).cloned())
    }

    fn ended(&self, room: u64) -> bool {
        self.cancelled.contains_key(&room)
            || matches!(self.rooms.get(room), None | Some(TransferPoll::Failed))
    }

    fn cancel_room(&mut self, room: u64, cache_id: Option<&str>) {
        let identities: Vec<_> = self
            .destinations
            .get(&room)
            .into_iter()
            .flatten()
            .map(|destination| destination.cache_id.clone())
            .chain(self.announced.get(&room).into_iter().flatten().cloned())
            .collect();
        let cancelled = self.cancelled.entry(room).or_default();
        cancelled.extend(identities);
        if let Some(cache_id) = cache_id {
            cancelled.insert(cache_id.to_owned());
        }
    }

    /// `room` gained state: start its unclaimed clock unless a request here
    /// tracks it.
    fn touch(&mut self, room: u64) {
        if !self.tracked.contains(&room) {
            self.unclaimed.entry(room).or_insert_with(Instant::now);
        }
    }

    /// Forget the rooms unclaimed for `ttl` or longer. Returns them, and the
    /// failure notices their pre-allocating or announcing Decode ranks are
    /// owed: a room this rank failed already told them.
    #[allow(clippy::type_complexity)]
    fn take_unclaimed(&mut self, ttl: Duration) -> (Vec<u64>, Vec<((String, u16), u64)>) {
        let mut expired: Vec<u64> = self
            .unclaimed
            .iter()
            .filter(|(_, since)| since.elapsed() >= ttl)
            .map(|(&room, _)| room)
            .collect();
        expired.sort_unstable();
        let mut notices = Vec::new();
        for &room in &expired {
            if self.rooms.get(room) != Some(TransferPoll::Failed) {
                let destinations = self.destinations.get(&room).map_or(&[][..], Vec::as_slice);
                let sessions: BTreeSet<&String> = destinations
                    .iter()
                    .filter(|destination| !destination.is_dummy())
                    .map(|destination| &destination.cache_id)
                    .chain(self.announced.get(&room).into_iter().flatten())
                    .collect();
                notices.extend(
                    sessions
                        .into_iter()
                        .filter_map(|session| self.route_of(session))
                        .map(|route| (route, room)),
                );
            }
            self.cancel_room(room, None);
            self.clear(room);
        }
        (expired, notices)
    }

    /// Forget everything kept for `room`.
    fn clear(&mut self, room: u64) {
        self.rooms.remove(room);
        self.tracked.remove(&room);
        self.unclaimed.remove(&room);
        self.destinations.remove(&room);
        self.cached_tokens.remove(&room);
        self.bootstrap_logprobs.remove(&room);
        self.bootstrap_topk_rows.remove(&room);
        self.layerwise_rooms.remove(&room);
        self.prefill_metadata.remove(&room);
        self.announced.remove(&room);
        self.pages_held.remove(&room);
        self.handoff_started.remove(&room);
        self.handshake_failures.remove(&room);
    }

    /// One complete, unique Decode-rank set.
    fn validate_fanout(&self, destinations: &[Destination]) -> Result<(), String> {
        let registrations = destinations
            .iter()
            .map(|destination| {
                self.registrations
                    .get(&destination.cache_id)
                    .ok_or_else(|| {
                        "CachePD request references an unregistered Decode session".to_owned()
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let sizes: BTreeSet<_> = registrations.iter().map(|r| r.decode_tp_size).collect();
        let expected: BTreeSet<_> = registrations
            .iter()
            .map(|r| r.planned.expected_decode_ranks.clone())
            .collect();
        if sizes.len() != 1 || expected.len() != 1 {
            return Err("Cache-transfer room has inconsistent TP metadata".to_owned());
        }
        let expected: BTreeSet<i64> = expected.into_iter().next().expect("one set");
        let actual: BTreeSet<i64> = registrations.iter().map(|r| r.decode_tp_rank).collect();
        if destinations.len() != expected.len() || actual != expected {
            return Err(
                "Cache-transfer room destination ranks disagree with the typed route plan"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

enum FailureStage {
    Handshake,
    Transfer,
}

struct Shared {
    transport: Arc<Transport>,
    layout: PrefillLayout,
    state: Mutex<State>,
    status_rank: i64,
    failed_session_ttl: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    layerwise: Option<Layerwise>,
    /// Decode allocates only after this rank's notice that it holds all
    /// prompt pages; prefill computation does not wait for Decode.
    deferred: bool,
    /// Layerwise: each transfer interval's fields.
    interval_fields: Vec<Option<BTreeSet<String>>>,
    /// Signaled when a layerwise room's bootstrap payload arrives.
    metadata_ready: Condvar,
    /// RoCE many-to-one full-transfer incast pacing knobs, parsed at startup.
    incast: IncastConfig,
    /// Weak handles to transfer worker queues so cancelling/failing a room
    /// immediately evicts any delayed continuation without holding queues open.
    transfer_queues: Vec<Weak<TransferQueue<QueuedChunk>>>,
}

const DEFAULT_INCAST_MIN_STAGGER_US: u64 = 2_000;
const MAX_INCAST_PER_RANK_US: u64 = 50_000;
/// Minimum transfer payload size (256 KiB) below which a transfer with few
/// spans skips incast pacing so tiny prompts/metadata incur zero stagger.
const INCAST_MIN_BYTES: u64 = 262_144;
/// Minimum `Copy::Spans` descriptor count at or above which sub-page span
/// bursts still engage pacing even when total payload bytes are small.
const INCAST_MIN_SPANS: usize = 256;

#[derive(Debug, Clone, Copy)]
struct IncastConfig {
    /// Opt-in bandwidth pacing target in GB/s (gigabytes per second, 1e9
    /// bytes/s). `0.0` (the default) disables pacing.
    pace_gbytes_per_sec: f64,
    min_stagger_us: u64,
}

impl Default for IncastConfig {
    fn default() -> Self {
        Self {
            pace_gbytes_per_sec: 0.0,
            min_stagger_us: DEFAULT_INCAST_MIN_STAGGER_US,
        }
    }
}

impl IncastConfig {
    fn is_enabled(&self) -> bool {
        self.pace_gbytes_per_sec > 0.0
    }

    fn parse_values(
        pace_gbytes_per_sec_raw: Option<&str>,
        min_stagger_us_raw: Option<&str>,
    ) -> Result<Self, String> {
        let pace_gbytes_per_sec = match pace_gbytes_per_sec_raw {
            None => 0.0,
            Some(raw) => {
                let parsed = raw.trim().parse::<f64>().map_err(|_| {
                    format!(
                        "TOKENSPEED_PD_INCAST_PACE_GBYTES_PER_SEC must be a non-negative finite number in GB/s (gigabytes per second, 1e9 bytes/s; 0 disables), got {raw:?}"
                    )
                })?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!(
                        "TOKENSPEED_PD_INCAST_PACE_GBYTES_PER_SEC must be a non-negative finite number in GB/s (gigabytes per second, 1e9 bytes/s; 0 disables), got {raw:?}"
                    ));
                }
                parsed
            }
        };
        let min_stagger_us = match min_stagger_us_raw {
            None => DEFAULT_INCAST_MIN_STAGGER_US,
            Some(raw) => {
                let parsed = raw.trim().parse::<u64>().map_err(|_| {
                    format!(
                        "TOKENSPEED_PD_INCAST_MIN_STAGGER_US must be an integer in 0..={MAX_INCAST_PER_RANK_US}, got {raw:?}"
                    )
                })?;
                if parsed > MAX_INCAST_PER_RANK_US {
                    return Err(format!(
                        "TOKENSPEED_PD_INCAST_MIN_STAGGER_US must be an integer in 0..={MAX_INCAST_PER_RANK_US}, got {parsed}"
                    ));
                }
                parsed
            }
        };
        Ok(Self {
            pace_gbytes_per_sec,
            min_stagger_us,
        })
    }

    fn from_env() -> Result<Self, StartError> {
        let pace_raw = match std::env::var("TOKENSPEED_PD_INCAST_PACE_GBYTES_PER_SEC") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => {
                return Err(StartError::Config(format!(
                    "TOKENSPEED_PD_INCAST_PACE_GBYTES_PER_SEC: {error}"
                )))
            }
        };
        let min_raw = match std::env::var("TOKENSPEED_PD_INCAST_MIN_STAGGER_US") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => {
                return Err(StartError::Config(format!(
                    "TOKENSPEED_PD_INCAST_MIN_STAGGER_US: {error}"
                )))
            }
        };
        Self::parse_values(pace_raw.as_deref(), min_raw.as_deref()).map_err(StartError::Config)
    }
}

/// Opt-in bandwidth-aware per-destination stagger for multi-sender
/// (`sender_count > 1`, e.g. sharded/head-partitioned `P(TP8) -> D(TP1)` or
/// multi-stage PP) full-KV RDMA WRITEs to mitigate RoCE switch incast drops and
/// multi-second QP retry timeouts.
///
/// Disabled by default (`pace_gbytes_per_sec == 0.0`), so lossless InfiniBand,
/// tuned lossless RoCE, and supernode clusters incur zero default overhead.
/// `sender_index` and `sender_count` come from the planner's actual concurrent
/// sender set across TP and PP stages for the destination Decode rank, so
/// single-sender routes (including replicated-KV models with `shard_count == 1`)
/// have `sender_count <= 1` and incur zero stagger.
///
/// Applied in `transfer_full` only (skipped on `transfer_layerwise`, where
/// producer-step pacing already spreads writes across intervals).
fn compute_pd_incast_stagger<'a>(
    room: u64,
    sender_index: usize,
    sender_count: usize,
    copies: impl IntoIterator<Item = &'a Copy>,
    cfg: IncastConfig,
) -> Duration {
    let pace_gbytes_per_sec = cfg.pace_gbytes_per_sec;
    if !pace_gbytes_per_sec.is_finite() || pace_gbytes_per_sec <= 0.0 || sender_count <= 1 {
        return Duration::ZERO;
    }
    let fanin = sender_count as u64;
    let slot = ((sender_index as u64) + (room % fanin)) % fanin;
    if slot == 0 {
        return Duration::ZERO;
    }
    let mut total_bytes: u64 = 0;
    let mut total_spans: usize = 0;
    for copy in copies {
        total_bytes = total_bytes.saturating_add(copy.bytes());
        if let Copy::Spans { lengths, .. } = copy {
            total_spans = total_spans.saturating_add(lengths.len());
        }
    }
    if total_bytes < INCAST_MIN_BYTES && total_spans < INCAST_MIN_SPANS {
        return Duration::ZERO;
    }
    // bytes / (GB/s * 1e3) == microseconds at `pace_gbytes_per_sec` GB/s (1e9 bytes/s).
    let bw_us = ((total_bytes as f64) / (pace_gbytes_per_sec * 1_000.0)) as u64;
    let per_rank_us = bw_us
        .max(cfg.min_stagger_us.min(MAX_INCAST_PER_RANK_US))
        .min(MAX_INCAST_PER_RANK_US);
    Duration::from_micros(slot.saturating_mul(per_rank_us))
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("the PD state lock is poisoned")
    }

    fn notify(&self, (endpoint, port): (String, u16), message: &StatusMessage) {
        let _ = self
            .transport
            .sockets
            .send_coalesced(&endpoint, port, message.to_frames());
    }

    fn notify_failed(&self, route: (String, u16), room: u64) {
        self.notify(
            route,
            &StatusMessage::bare(room, TransferPoll::Failed, self.status_rank),
        );
    }

    /// Fail a room and tell every destination that pre-allocated for it or
    /// announced it.
    fn abort_room(&self, room: u64, reason: &str) {
        self.end_room(room, reason, Some(FailureStage::Transfer));
    }

    /// Cancellation uses the same retirement fence, without reporting a transfer error.
    fn cancel_room(&self, room: u64, reason: &str) {
        self.end_room(room, reason, None);
    }

    fn end_room(&self, room: u64, reason: &str, failure: Option<FailureStage>) {
        let routes: Vec<_> = {
            let mut state = self.state();
            // Once per room: a room's later chunks fail here again.
            let counted = state.rooms.get(room) == Some(TransferPoll::Failed)
                || state.rooms.has_failure(room);
            if let (Some(stage), false) = (failure, counted) {
                if let Some(metrics) = &self.metrics {
                    metrics.record_failure();
                }
                if matches!(stage, FailureStage::Handshake) {
                    state.handshake_failures.insert(room);
                }
            }
            // Timeout/failure must reject manifests arriving after this
            // request is forgotten, just like an explicit cancellation.
            state.cancel_room(room, None);
            state.rooms.record_failure(room, reason);
            state.rooms.update(room, TransferPoll::Failed);
            state.touch(room);
            let destinations = state.destinations.remove(&room).unwrap_or_default();
            let announced = state.announced.remove(&room).unwrap_or_default();
            state.pages_held.remove(&room);
            let sessions: BTreeSet<&String> = destinations
                .iter()
                .filter(|destination| !destination.is_dummy())
                .map(|destination| &destination.cache_id)
                .chain(&announced)
                .collect();
            sessions
                .into_iter()
                .filter_map(|session| {
                    let route = state.route_of(session);
                    if route.is_none() {
                        tracing::error!(
                            room,
                            session,
                            "cannot notify Decode of a failed room: unregistered session"
                        );
                    }
                    route
                })
                .collect()
        };
        for route in routes {
            self.notify_failed(route, room);
        }
        self.cancel_delayed(room);
    }

    /// Evict any delayed incast-paced continuation for `room` so its
    /// `PendingChunk` retires immediately on cancellation or failure.
    fn cancel_delayed(&self, room: u64) {
        for weak in &self.transfer_queues {
            if let Some(queue) = weak.upgrade() {
                queue.cancel_where(|queued| queued.chunk.room() == room);
            }
        }
    }

    fn handle(&self, frames: &[Bytes]) {
        if wire::is_registration(frames) {
            self.handle_registration(frames);
        } else if wire::is_cancellation(frames) {
            self.handle_cancellation(frames);
        } else if wire::is_announce(frames) {
            self.handle_announcement(frames);
        } else {
            self.handle_preallocation(frames);
        }
    }

    /// A Decode rank holds a room's request. Every announcement is
    /// answered: at once when the room failed or its request already holds
    /// its pages, else when it does (`PrefillOutbox::mark_pages_held`) or
    /// fails. Under early allocation the announcing rank has nothing to
    /// wait for.
    fn handle_announcement(&self, frames: &[Bytes]) {
        let (room, cache_id) = match wire::announce_route(frames) {
            Ok(route) => route,
            Err(error) => {
                tracing::error!(%error, "rejecting a malformed CachePD announcement");
                return;
            }
        };
        let (route, status) = {
            let mut state = self.state();
            if state
                .pending_registrations
                .iter()
                .any(|pending| pending.cache_id == cache_id)
            {
                // Replayed once the registration is applied, as a manifest.
                state
                    .pending_manifests
                    .entry(cache_id)
                    .or_default()
                    .push(frames.to_vec());
                return;
            }
            let Some(route) = state.route_of(&cache_id) else {
                tracing::error!(room, cache_id, "announcement names an unregistered cache");
                return;
            };
            let failed = !state.registrations.contains_key(&cache_id)
                || state.cancelled.contains_key(&room)
                || state.rooms.get(room) == Some(TransferPoll::Failed);
            let status = if failed {
                // The room's tombstone lives as long as the caches it is
                // bound to: this one will send nothing more for the room.
                if state.registrations.contains_key(&cache_id)
                    && state.cancelled.contains_key(&room)
                {
                    state.cancel_room(room, Some(&cache_id));
                }
                Some(TransferPoll::Failed)
            } else if !self.deferred {
                Some(TransferPoll::Bootstrapped)
            } else {
                state.announced.entry(room).or_default().insert(cache_id);
                state.touch(room);
                state
                    .pages_held
                    .contains_key(&room)
                    .then_some(TransferPoll::Bootstrapped)
            };
            (route, status)
        };
        if let Some(status) = status {
            self.notify(route, &StatusMessage::bare(room, status, self.status_rank));
        }
    }

    fn handle_cancellation(&self, frames: &[Bytes]) {
        let (room, cache_id) = match wire::cancellation_route(frames) {
            Ok(route) => route,
            Err(error) => {
                tracing::error!(%error, "rejecting a malformed CachePD cancellation");
                return;
            }
        };
        let active = {
            let mut state = self.state();
            let Some(route) = state.route_of(&cache_id) else {
                tracing::error!(room, cache_id, "cancellation names an unregistered cache");
                return;
            };
            let active = state.registrations.contains_key(&cache_id)
                || state
                    .pending_registrations
                    .iter()
                    .any(|pending| pending.cache_id == cache_id);
            if active {
                state.cancel_room(room, Some(&cache_id));
            }
            state.cancellation_replies.insert((room, cache_id), route);
            active
        };
        // A superseded cache has already passed the registration write gate.
        // Its delayed cancellation must not cancel a newer cache's request.
        if active {
            self.cancel_room(room, "Decode cancelled the KV receive");
        }
        self.flush_cancellations();
    }

    /// This also runs without any registered Prefill request: an unclaimed
    /// room's cancellation must not wait for the bootstrap TTL or a forward.
    fn flush_cancellations(&self) {
        let replies = self.state().take_cancellation_replies();
        for ((room, cache_id), (endpoint, port)) in replies {
            let _ = self.transport.sockets.send_coalesced(
                &endpoint,
                port,
                wire::cancellation_ack_frames(room, &cache_id, self.status_rank),
            );
        }
    }

    /// Plan the route a Decode rank's registration asks of this rank.
    fn plan_registration(&self, frames: &[Bytes]) -> Result<Registration, String> {
        let info = RegistrationInfo::from_frames(frames).map_err(|error| error.0)?;
        let planned = plan_registration(&self.layout, &info).map_err(|error| error.0)?;
        Ok(Registration {
            endpoint: info.endpoint,
            port: info.port,
            cache_id: info.cache_id,
            session_id: info.session_id,
            decode_tp_size: info.tp_size,
            decode_tp_rank: info.tp_rank,
            arena_base: info.arena_base,
            layout: Arc::new(info.layout),
            planned: Arc::new(planned),
        })
    }

    fn handle_registration(&self, frames: &[Bytes]) {
        let (Ok((_, _, cache_id)), Ok(id)) = (
            wire::registration_route(frames),
            wire::registration_id(frames),
        ) else {
            tracing::error!("rejecting a malformed CachePD registration");
            return;
        };
        self.state()
            .pending_registrations
            .push_back(PendingRegistration {
                frames: frames.to_vec(),
                cache_id,
                registration: self.plan_registration(frames).ok(),
                id,
            });
        self.flush_registrations();
    }

    fn flush_registrations(&self) {
        // Keep deferred routes visible to cancellation and worker failures.
        // Only the control receiver mutates the registration queue.
        let pending = self.state().pending_registrations.clone();
        let mut waiting: VecDeque<PendingRegistration> = VecDeque::new();
        for registration in pending {
            if waiting
                .iter()
                .any(|earlier| earlier.conflicts(&registration))
                || !self.try_registration(&registration)
            {
                waiting.push_back(registration);
                continue;
            }
            let manifests = {
                let mut state = self.state();
                let index = state
                    .pending_registrations
                    .iter()
                    .position(|item| item.frames == registration.frames)
                    .expect("registration is still pending");
                state.pending_registrations.remove(index);
                state
                    .pending_manifests
                    .remove(&registration.cache_id)
                    .unwrap_or_default()
            };
            for frames in manifests {
                self.handle(&frames);
            }
        }
    }

    /// Never wait for a native write on the control receiver. The guards
    /// fence replacement against the affected cache's writes, not other D ranks.
    fn try_registration(&self, pending: &PendingRegistration) -> bool {
        let gates: Vec<_> = {
            let state = self.state();
            state
                .registrations
                .values()
                .filter(|previous| {
                    // An identical registration (a resend, or the same cache
                    // registering again after a route change) replaces
                    // nothing, so it waits for no writer.
                    pending.registration.as_ref() != Some(*previous)
                        && (previous.cache_id == pending.cache_id
                            || pending.registration.as_ref().is_some_and(|next| {
                                (previous.endpoint == next.endpoint && previous.port == next.port)
                                    || previous.session_id == next.session_id
                            }))
                })
                .map(|previous| state.registration_gates[&previous.cache_id].clone())
                .collect()
        };
        let mut guards = Vec::with_capacity(gates.len());
        for gate in &gates {
            match gate.try_write() {
                Ok(guard) => guards.push(guard),
                Err(std::sync::TryLockError::WouldBlock) => return false,
                Err(std::sync::TryLockError::Poisoned(error)) => guards.push(error.into_inner()),
            }
        }
        let frames = &pending.frames;
        let registered = self.plan_registration(frames).and_then(|registration| {
            let state = self.state();
            let cache_id = registration.cache_id.clone();
            // A delayed registration must not revive a superseded cache and
            // retire the current one, even if its transport address is reused.
            if state.rejected.contains_key(&cache_id) {
                return Err("registration for a retired CachePD cache instance".to_owned());
            }
            if state
                .registrations
                .get(&cache_id)
                .is_some_and(|previous| *previous != registration)
            {
                return Err("conflicting registration for an active CachePD session".to_owned());
            }
            let retired: Vec<_> = state
                .registrations
                .values()
                .filter(|previous| {
                    previous.cache_id != cache_id
                        && ((previous.endpoint == registration.endpoint
                            && previous.port == registration.port)
                            || previous.session_id == registration.session_id)
                })
                .map(|previous| {
                    (
                        previous.endpoint.clone(),
                        previous.port,
                        previous.cache_id.clone(),
                    )
                })
                .collect();
            drop(state);
            // Keep each old reply route available while its unfinished rooms
            // fail. New requests may only refer to the new cache identity.
            for (endpoint, port, old_id) in retired {
                self.reject_session(endpoint, port, &old_id, "cache instance superseded");
            }
            let route = (registration.endpoint.clone(), registration.port);
            let mut state = self.state();
            state.failed_sessions.remove(&cache_id);
            state
                .registration_gates
                .entry(cache_id.clone())
                .or_insert_with(|| Arc::new(RwLock::new(())));
            state.registrations.insert(cache_id.clone(), registration);
            Ok((route, cache_id))
        });
        match registered {
            Ok(((endpoint, port), cache_id)) => {
                // Only now may the Decode rank publish manifests for this
                // cache. A lost acknowledgment is resent with the
                // registration, which reinstalls the same entry.
                if let Some(id) = pending.id {
                    let _ = self.transport.sockets.send_coalesced(
                        &endpoint,
                        port,
                        wire::registration_ack_frames(id, &cache_id, self.status_rank),
                    );
                }
            }
            Err(reason) => {
                tracing::error!(reason, "rejecting a CachePD Decode registration");
                if let Ok((endpoint, port, cache_id)) = wire::registration_route(frames) {
                    if let Some(id) = pending.id {
                        let _ = self.transport.sockets.send_coalesced(
                            &endpoint,
                            port,
                            wire::registration_reject_frames(
                                id,
                                &cache_id,
                                self.status_rank,
                                &reason,
                            ),
                        );
                    }
                    self.reject_session(endpoint, port, &cache_id, &reason);
                }
            }
        }
        true
    }

    /// Invalidate a session and fail the rooms that reference it.
    fn reject_session(&self, endpoint: String, port: u16, cache_id: &str, reason: &str) {
        let affected: Vec<u64> = self
            .state()
            .destinations
            .iter()
            .filter(|(_, destinations)| {
                destinations
                    .iter()
                    .any(|destination| destination.cache_id == cache_id)
            })
            .map(|(&room, _)| room)
            .collect();
        let announced: Vec<u64> = self
            .state()
            .announced
            .iter()
            .filter(|(room, sessions)| sessions.contains(cache_id) && !affected.contains(room))
            .map(|(&room, _)| room)
            .collect();
        for room in affected.into_iter().chain(announced) {
            self.end_room(
                room,
                &format!("Decode session {cache_id} registration rejected: {reason}"),
                Some(FailureStage::Handshake),
            );
        }
        let mut state = self.state();
        state.registrations.remove(cache_id);
        state.registration_gates.remove(cache_id);
        state.rejected.insert(cache_id.to_owned(), (endpoint, port));
        state.cancelled.retain(|_, identities| {
            // Unbound cancellations have no cache lifetime to retire yet.
            let bound = !identities.is_empty();
            identities.remove(cache_id);
            !bound || !identities.is_empty()
        });
    }

    fn handle_preallocation(&self, frames: &[Bytes]) {
        let (room, cache_id) = match wire::preallocation_route(frames) {
            Ok(route) => route,
            Err(error) => {
                tracing::error!(%error, "rejecting a malformed CachePD pre-allocation");
                return;
            }
        };
        tracing::debug!(room, cache_id, "event=ts_prefill_manifest_received");
        {
            let mut state = self.state();
            if state
                .pending_registrations
                .iter()
                .any(|pending| pending.cache_id == cache_id)
            {
                state
                    .pending_manifests
                    .entry(cache_id)
                    .or_default()
                    .push(frames.to_vec());
                return;
            }
        }
        if let Err(reason) = self.accept_preallocation(room, &cache_id, frames) {
            tracing::error!(room, reason, "rejecting CachePD pre-allocation metadata");
            self.end_room(
                room,
                &format!("invalid pre-allocation metadata: {reason}"),
                Some(FailureStage::Handshake),
            );
            match self.state().route_of(&cache_id) {
                Some(route) => self.notify_failed(route, room),
                None => tracing::error!(room, "cannot notify a malformed Decode peer"),
            }
        }
    }

    fn accept_preallocation(
        &self,
        room: u64,
        cache_id: &str,
        frames: &[Bytes],
    ) -> Result<(), String> {
        let started = tracing::enabled!(tracing::Level::DEBUG).then(Instant::now);
        tracing::debug!(room, cache_id, "event=ts_prefill_manifest_processing");
        let registration = self
            .state()
            .registrations
            .get(cache_id)
            .cloned()
            .ok_or("CachePD request references an unregistered Decode session")?;
        let route = (registration.endpoint.clone(), registration.port);
        let cancelled = {
            let mut state = self.state();
            if state.cancelled.contains_key(&room) {
                state.cancel_room(room, Some(cache_id));
            }
            state.cancelled.contains_key(&room)
                || state.rooms.get(room) == Some(TransferPoll::Failed)
        };
        if cancelled {
            self.notify_failed(route, room);
            return Ok(());
        }
        if self.deferred {
            // A Decode rank that follows the order announces the room and
            // allocates only after this rank's notice. One that does not
            // (an older build, a stale route) fails here instead of holding
            // pages for a prompt this rank may not be able to compute.
            let state = self.state();
            if !state
                .announced
                .get(&room)
                .is_some_and(|sessions| sessions.contains(cache_id))
                || !state.pages_held.contains_key(&room)
            {
                return Err(
                    "pre-allocation for a room that was not announced or does not hold its \
                     pages yet (deferred decode allocation)"
                        .to_owned(),
                );
            }
        }
        let preallocation = Preallocation::from_frames(frames).map_err(|error| error.0)?;
        if preallocation.manifest.is_none() != registration.is_dummy() {
            return Err("CachePD request kind disagrees with its registration".to_owned());
        }
        if let Some(manifest) = &preallocation.manifest {
            validate_manifest(manifest, &registration.layout, "destination")
                .map_err(|error| error.0)?;
        }
        let mut state = self.state();
        let mut destinations = state.destinations.get(&room).cloned().unwrap_or_default();
        if destinations
            .iter()
            .any(|destination| destination.cache_id == cache_id)
        {
            return Err("duplicate CachePD pre-allocation for Decode session".to_owned());
        }
        destinations.push(Destination {
            cache_id: cache_id.to_owned(),
            manifest: preallocation.manifest.map(Arc::new),
        });
        let expected = registration.planned.expected_decode_ranks.len();
        if destinations.len() > expected {
            return Err("pre-allocation exceeds destination fanout".to_owned());
        }
        let complete = destinations.len() == expected;
        if complete {
            state.validate_fanout(&destinations)?;
        }
        // A transfer worker may have failed the room since the check above.
        if state.cancelled.contains_key(&room)
            || state.rooms.get(room) == Some(TransferPoll::Failed)
        {
            drop(state);
            self.notify_failed(route, room);
            return Ok(());
        }
        state.destinations.insert(room, destinations);
        state.touch(room);
        if complete {
            state.rooms.update(room, TransferPoll::Bootstrapped);
        }
        drop(state);
        tracing::debug!(
            room,
            cache_id,
            complete,
            expected,
            elapsed_ms = started.map(|at| at.elapsed().as_secs_f64() * 1000.0),
            "event=ts_prefill_manifest_accepted"
        );
        Ok(())
    }

    /// Drop the rooms no request here claimed within `ttl`, telling each
    /// Decode rank that pre-allocated for one or announced it that it failed.
    fn drop_unclaimed(&self, ttl: Duration) {
        let (expired, notices) = self.state().take_unclaimed(ttl);
        if !expired.is_empty() {
            tracing::warn!(
                rooms = ?expired,
                ?ttl,
                "dropping rooms no request on this rank claimed"
            );
        }
        for (route, room) in notices {
            self.notify_failed(route, room);
        }
    }

    fn session_failed(&self, cache_id: &str) -> bool {
        if self.failed_session_ttl.is_zero() {
            return false;
        }
        let mut state = self.state();
        match state.failed_sessions.get(cache_id) {
            None => false,
            Some(at) if at.elapsed() < self.failed_session_ttl => true,
            Some(_) => {
                state.failed_sessions.remove(cache_id);
                false
            }
        }
    }

    fn mark_session_failed(&self, cache_id: &str) {
        if self.failed_session_ttl.is_zero() {
            return;
        }
        tracing::warn!(
            session = cache_id,
            ttl = ?self.failed_session_ttl,
            "Decode session marked failed"
        );
        self.state()
            .failed_sessions
            .insert(cache_id.to_owned(), Instant::now());
    }

    /// Run one chunk of transfer work.
    fn transfer(&self, chunk: Chunk) -> Result<TransferOutcome, String> {
        match chunk {
            Chunk::Full {
                room,
                source,
                bootstrap_token,
                spec_candidate_ids,
                enqueued_at,
            } => self.transfer_full(
                room,
                source.as_deref(),
                bootstrap_token,
                spec_candidate_ids,
                enqueued_at,
            ),
            Chunk::PreparedFull(prepared) => self.transfer_prepared_full(*prepared),
            Chunk::Layerwise {
                room,
                selection,
                target_steps,
                final_window,
            } => {
                self.transfer_layerwise(room, &selection, &target_steps, final_window.is_some())?;
                Ok(TransferOutcome::Done)
            }
        }
    }

    /// The copies that move `source` to one Decode rank, per entry of
    /// `steps` (the fields each moves; `None`: every field).
    fn plan_copies(
        &self,
        registration: &Registration,
        source: Source<'_>,
        destination: &Destination,
        steps: &[Option<BTreeSet<String>>],
    ) -> Result<Vec<Vec<Copy>>, String> {
        let manifest = destination
            .manifest
            .as_deref()
            .ok_or("a dummy destination has no manifest to send to")?;
        Transfer {
            layout: &self.layout.local,
            arena_base: self.layout.arena_base,
            destination_base: registration.arena_base,
            destination_tp_rank: registration.decode_tp_rank,
            destination_layout: &registration.layout,
            source,
            destination: manifest,
            fragments: &registration.planned.fragments,
            owner_filters: &registration.planned.owner_filters,
        }
        .copies(steps)
        .map_err(|error| error.0)
    }

    /// The live destinations' registrations, failing if one's session failed.
    fn live_registrations(
        &self,
        destinations: &[Destination],
    ) -> Result<Vec<Registration>, String> {
        destinations
            .iter()
            .map(|destination| {
                if self.session_failed(&destination.cache_id) {
                    return Err(format!(
                        "Decode session {} is not alive",
                        destination.cache_id
                    ));
                }
                self.state()
                    .registrations
                    .get(&destination.cache_id)
                    .cloned()
                    .ok_or_else(|| {
                        "CachePD request references an unregistered Decode session".to_owned()
                    })
            })
            .collect()
    }

    fn write_copies(
        &self,
        room: u64,
        registration: &Registration,
        copies: &[Copy],
    ) -> Result<(), String> {
        let gate = self
            .state()
            .registration_gates
            .get(&registration.cache_id)
            .cloned()
            .ok_or("CachePD transfer references a retired cache instance")?;
        let _gate = gate.read().unwrap_or_else(|error| error.into_inner());
        // A worker can hold a planned registration across a cache replacement.
        // Checking under the gate prevents its stale copies from reaching the
        // new memory at a reused transport address.
        if !self
            .state()
            .registrations
            .contains_key(&registration.cache_id)
        {
            return Err("CachePD transfer references a retired cache instance".to_owned());
        }
        if self.state().ended(room) {
            return Err("CachePD transfer room was cancelled or ended".to_owned());
        }
        let started = Instant::now();
        if let Err(error) =
            self.transport
                .write_cache(&registration.session_id, &registration.cache_id, copies)
        {
            self.state().uncertain.insert(room);
            self.mark_session_failed(&registration.cache_id);
            return Err(format!(
                "Mooncake transfer failed for {}:{}: {error}",
                registration.endpoint, registration.port
            ));
        }
        if let Some(metrics) = &self.metrics {
            metrics.observe_latency(started.elapsed().as_secs_f64());
            metrics.record_size(copies.iter().map(Copy::bytes).sum());
        }
        Ok(())
    }

    /// Tell every destination the room's KV arrived, with its bootstrap
    /// payload, and mark it done.
    fn report_success(
        &self,
        room: u64,
        registrations: &[Registration],
        bootstrap_token: i64,
        spec_candidate_ids: &Option<Vec<i32>>,
    ) {
        let (cached_tokens, bootstrap_logprob, bootstrap_topk_row) = {
            let state = self.state();
            if state.ended(room) {
                return;
            }
            (
                state.cached_tokens.get(&room).copied().unwrap_or(0),
                state.bootstrap_logprobs.get(&room).copied(),
                state.bootstrap_topk_rows.get(&room).cloned(),
            )
        };
        let message = StatusMessage {
            room,
            status: TransferPoll::Success,
            prefill_rank: self.status_rank,
            bootstrap_token,
            spec_candidate_ids: spec_candidate_ids.clone(),
            cached_tokens,
            bootstrap_logprob,
            bootstrap_topk_row,
        };
        for registration in registrations {
            self.notify((registration.endpoint.clone(), registration.port), &message);
        }
        let mut state = self.state();
        state.rooms.update(room, TransferPoll::Success);
        state.destinations.remove(&room);
    }

    /// Wait until the producer step `target` landed, failing if the room ends or a
    /// destination's session fails first.
    fn wait_for_step(
        &self,
        address: usize,
        target: u64,
        room: u64,
        sessions: &[String],
    ) -> Result<(), String> {
        let mut next_session_check = Instant::now();
        loop {
            if self.state().ended(room) {
                return Err(format!(
                    "Cache-transfer layerwise wait aborted for room {room}"
                ));
            }
            let now = Instant::now();
            if !sessions.is_empty() && now >= next_session_check {
                if sessions.iter().any(|session| self.session_failed(session)) {
                    return Err(format!(
                        "Cache-transfer layerwise peer failed for room {room}"
                    ));
                }
                next_session_check = now + Duration::from_millis(100);
            }
            if step_ready(ready_step(address), target) {
                return Ok(());
            }
            thread::sleep(Duration::from_micros(100));
        }
    }

    /// Send one layerwise chunk an interval at a time; the last one reports
    /// the room done once its bootstrap payload arrived.
    fn transfer_layerwise(
        &self,
        room: u64,
        selection: &Selection,
        target_steps: &[u64],
        is_last: bool,
    ) -> Result<(), String> {
        let address = self
            .layerwise
            .as_ref()
            .map(|layerwise| layerwise.step_address)
            .ok_or("Cache-transfer layerwise transfer has no producer step counter")?;
        let destinations: Vec<Destination> = self
            .state()
            .destinations
            .get(&room)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|destination| !destination.is_dummy())
            .collect();
        if destinations.is_empty() {
            return Err("CachePD transfer room has no destinations".to_owned());
        }
        let registrations = self.live_registrations(&destinations)?;
        let sessions: Vec<String> = destinations.iter().map(|d| d.cache_id.clone()).collect();
        // Every peer's copies of every interval, planned once, before any DMA.
        let plans = registrations
            .iter()
            .zip(&destinations)
            .map(|(registration, destination)| {
                self.plan_copies(
                    registration,
                    Source::Selection(selection),
                    destination,
                    &self.interval_fields,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (interval, &target) in target_steps.iter().enumerate() {
            self.wait_for_step(address, target, room, &sessions)?;
            for (registration, plan) in registrations.iter().zip(&plans) {
                let copies = plan
                    .get(interval)
                    .ok_or("a layerwise plan has fewer intervals than the chunk")?;
                if !copies.is_empty() {
                    self.write_copies(room, registration, copies)?;
                }
            }
        }
        tracing::debug!(
            room,
            intervals = target_steps.len(),
            is_last,
            "layerwise chunk sent"
        );
        if !is_last {
            return Ok(());
        }
        // The final chunk's bootstrap payload comes with the remote decode.
        let (bootstrap_token, spec_candidate_ids) = loop {
            let mut state = self.state();
            if state.ended(room) {
                return Ok(());
            }
            if let Some(metadata) = state.prefill_metadata.remove(&room) {
                break metadata;
            }
            let (_state, _) = self
                .metadata_ready
                .wait_timeout(state, Duration::from_millis(100))
                .expect("the PD state lock is poisoned");
        };
        self.report_success(room, &registrations, bootstrap_token, &spec_candidate_ids);
        Ok(())
    }

    /// Write one room's KV to every destination and report. When incast pacing
    /// is enabled and a destination's stagger deadline is still in the future,
    /// returns `TransferOutcome::Deferred` so the worker yields to ready rooms
    /// instead of sleeping and head-of-line blocking its queue.
    fn transfer_full(
        &self,
        room: u64,
        source: Option<&Manifest>,
        bootstrap_token: i64,
        spec_candidate_ids: Option<Vec<i32>>,
        enqueued_at: Instant,
    ) -> Result<TransferOutcome, String> {
        let destinations = self
            .state()
            .destinations
            .get(&room)
            .cloned()
            .filter(|destinations| !destinations.is_empty())
            .ok_or("CachePD transfer room has no destinations")?;
        if destinations.iter().any(Destination::is_dummy) {
            // This rank only joins the status agreement for the room.
            let mut state = self.state();
            if state.rooms.get(room).is_some() {
                state.rooms.update(room, TransferPoll::Success);
                state.destinations.remove(&room);
            }
            return Ok(TransferOutcome::Done);
        }
        let registrations = self.live_registrations(&destinations)?;
        let source = source.ok_or("Cache-transfer source manifest is unavailable")?;
        let mut prepared = Vec::with_capacity(destinations.len());
        for (destination, registration) in destinations.iter().zip(registrations) {
            let copies = self
                .plan_copies(
                    &registration,
                    Source::Manifest(source),
                    destination,
                    &[None],
                )?
                .pop()
                .unwrap_or_default();
            let stagger = compute_pd_incast_stagger(
                room,
                registration.planned.sender_index,
                registration.planned.sender_count,
                copies.iter(),
                self.incast,
            );
            prepared.push(PreparedDestination {
                stagger,
                registration,
                copies,
            });
        }
        if prepared.len() > 1 && prepared.iter().any(|dest| !dest.stagger.is_zero()) {
            prepared.sort_by_key(|dest| (dest.stagger, dest.registration.decode_tp_rank));
        }
        let total = prepared.len();
        self.transfer_prepared_full(PreparedFull {
            room,
            enqueued_at,
            bootstrap_token,
            spec_candidate_ids,
            pending: prepared.into(),
            completed_registrations: Vec::with_capacity(total),
        })
    }

    /// Continue sending a planned full transfer, deferring back to the worker's
    /// delay queue whenever the next destination's stagger deadline is in the
    /// future. Kept outside `write_copies` so `kv_transfer_latency_seconds`
    /// records only the actual `write_cache` duration.
    fn transfer_prepared_full(
        &self,
        mut prepared: PreparedFull,
    ) -> Result<TransferOutcome, String> {
        while let Some(next) = prepared.pending.front() {
            if !next.stagger.is_zero() {
                let deadline = prepared.enqueued_at + next.stagger;
                let remaining = deadline.saturating_duration_since(Instant::now());
                if !remaining.is_zero() {
                    tracing::debug!(
                        room = prepared.room,
                        decode_tp_rank = next.registration.decode_tp_rank,
                        sender_index = next.registration.planned.sender_index,
                        sender_count = next.registration.planned.sender_count,
                        stagger_us = next.stagger.as_micros() as u64,
                        wait_us = remaining.as_micros() as u64,
                        "deferring CachePD full transfer for incast pacing"
                    );
                    return Ok(TransferOutcome::Deferred {
                        deadline,
                        chunk: Chunk::PreparedFull(Box::new(prepared)),
                    });
                }
            }
            let dest = prepared.pending.pop_front().expect("checked front");
            if self.session_failed(&dest.registration.cache_id) {
                return Err(format!(
                    "Decode session {} is not alive",
                    dest.registration.cache_id
                ));
            }
            self.write_copies(prepared.room, &dest.registration, &dest.copies)?;
            prepared.completed_registrations.push(dest.registration);
        }
        self.report_success(
            prepared.room,
            &prepared.completed_registrations,
            prepared.bootstrap_token,
            &prepared.spec_candidate_ids,
        );
        Ok(TransferOutcome::Done)
    }

    fn run_worker(&self, queue: &mpsc::Receiver<QueuedChunk>) {
        while let Ok(queued) = queue.recv() {
            let QueuedChunk {
                chunk,
                retirement: _retirement,
            } = queued;
            let room = chunk.room();
            if !self.state().ended(room) {
                tracing::debug!(room, "PD transfer worker received chunk");
                match self.transfer(chunk) {
                    Ok(TransferOutcome::Done) => {
                        tracing::debug!(room, "PD transfer worker finished chunk");
                    }
                    Ok(TransferOutcome::Deferred { .. }) => {
                        debug_assert!(false, "unpaced worker should never defer a chunk");
                        if !self.state().ended(room) {
                            tracing::error!(
                                room,
                                "CachePD transfer unexpectedly deferred on unpaced worker"
                            );
                            self.abort_room(
                                room,
                                "CachePD transfer unexpectedly deferred on unpaced worker",
                            );
                        }
                    }
                    Err(reason) => {
                        if !self.state().ended(room) {
                            tracing::error!(room, reason, "CachePD transfer failed");
                            self.abort_room(room, &format!("CachePD transfer failed: {reason}"));
                        }
                    }
                }
            }
        }
    }

    fn run_paced_worker(&self, queue: &TransferQueue<QueuedChunk>) {
        let _exit = WorkerExitGuard(queue);
        while let Some(queued) = queue.recv() {
            let QueuedChunk { chunk, retirement } = queued;
            let room = chunk.room();
            if !self.state().ended(room) {
                tracing::debug!(room, "PD transfer worker received chunk");
                match self.transfer(chunk) {
                    Ok(TransferOutcome::Done) => {
                        tracing::debug!(room, "PD transfer worker finished chunk");
                    }
                    Ok(TransferOutcome::Deferred { deadline, chunk }) => {
                        queue.delay(deadline, QueuedChunk { chunk, retirement });
                        // Close the race with a concurrent `end_room`: if the
                        // room ended before `queue.delay` became visible to
                        // `cancel_delayed`, evict our entry now.
                        if self.state().ended(room) {
                            queue.cancel_where(|queued| queued.chunk.room() == room);
                        }
                    }
                    Err(reason) => {
                        if !self.state().ended(room) {
                            tracing::error!(room, reason, "CachePD transfer failed");
                            self.abort_room(room, &format!("CachePD transfer failed: {reason}"));
                        }
                    }
                }
            }
        }
    }
}

/// Ensures a paced worker's queue rejects further pushes and drops any queued
/// items if the worker exits or panics, matching `mpsc::Receiver` drop behavior.
struct WorkerExitGuard<'a, T>(&'a TransferQueue<T>);

impl<T> Drop for WorkerExitGuard<'_, T> {
    fn drop(&mut self) {
        self.0.mark_worker_stopped();
    }
}

struct DelayedItem<T> {
    deadline: Instant,
    seq: u64,
    item: T,
}

impl<T> PartialEq for DelayedItem<T> {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.seq == other.seq
    }
}

impl<T> Eq for DelayedItem<T> {}

impl<T> PartialOrd for DelayedItem<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for DelayedItem<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap: earliest deadline first, then FIFO by sequence number.
        other
            .deadline
            .cmp(&self.deadline)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct TransferQueueState<T> {
    ready: VecDeque<T>,
    delayed: BinaryHeap<DelayedItem<T>>,
    next_seq: u64,
    closed: bool,
    worker_stopped: bool,
}

/// Per-worker transfer queue with a non-blocking min-heap delay queue for
/// opt-in incast-paced full transfers.
///
/// When a transfer defers until its stagger deadline, the worker keeps serving
/// ready items immediately instead of sleeping; once a delayed item's deadline
/// arrives, it takes priority over newly queued ready items.
struct TransferQueue<T> {
    state: Mutex<TransferQueueState<T>>,
    wake: Condvar,
}

impl<T> TransferQueue<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new(TransferQueueState {
                ready: VecDeque::new(),
                delayed: BinaryHeap::new(),
                next_seq: 0,
                closed: false,
                worker_stopped: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn push(&self, item: T) -> Result<(), T> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.worker_stopped {
            return Err(item);
        }
        state.ready.push_back(item);
        self.wake.notify_one();
        Ok(())
    }

    fn delay(&self, deadline: Instant, item: T) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let seq = state.next_seq;
        state.next_seq = state.next_seq.wrapping_add(1);
        state.delayed.push(DelayedItem {
            deadline,
            seq,
            item,
        });
        self.wake.notify_one();
    }

    fn cancel_where(&self, mut pred: impl FnMut(&T) -> bool) {
        let removed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.ready.is_empty() && state.delayed.is_empty() {
                return;
            }
            let mut removed = Vec::new();
            if !state.ready.is_empty() {
                let mut kept_ready = VecDeque::with_capacity(state.ready.len());
                for item in state.ready.drain(..) {
                    if pred(&item) {
                        removed.push(item);
                    } else {
                        kept_ready.push_back(item);
                    }
                }
                state.ready = kept_ready;
            }
            if !state.delayed.is_empty() {
                let mut kept_delayed = BinaryHeap::with_capacity(state.delayed.len());
                for entry in state.delayed.drain() {
                    if pred(&entry.item) {
                        removed.push(entry.item);
                    } else {
                        kept_delayed.push(entry);
                    }
                }
                state.delayed = kept_delayed;
            }
            if !removed.is_empty() {
                self.wake.notify_one();
            }
            removed
        };
        // Drop evicted items outside `self.state` so `PendingChunk::drop` never
        // acquires `Shared.state` while holding `TransferQueue.state`.
        drop(removed);
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        self.wake.notify_all();
    }

    /// Called on worker exit or panic unwind so future `push` calls fail fast
    /// and any remaining queued items retire outside the queue lock.
    fn mark_worker_stopped(&self) {
        let drained = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.worker_stopped = true;
            let mut drained = Vec::with_capacity(state.ready.len() + state.delayed.len());
            drained.extend(state.ready.drain(..));
            drained.extend(state.delayed.drain().map(|entry| entry.item));
            self.wake.notify_all();
            drained
        };
        drop(drained);
    }

    #[cfg(test)]
    fn delayed_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .delayed
            .len()
    }

    fn recv(&self) -> Option<T> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(top) = state.delayed.peek() {
                if top.deadline <= Instant::now() {
                    return state.delayed.pop().map(|entry| entry.item);
                }
            }
            if let Some(item) = state.ready.pop_front() {
                return Some(item);
            }
            if let Some(top) = state.delayed.peek() {
                let wait = top.deadline.saturating_duration_since(Instant::now());
                if wait.is_zero() {
                    return state.delayed.pop().map(|entry| entry.item);
                }
                let (guard, _) = self
                    .wake
                    .wait_timeout(state, wait)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
                continue;
            }
            if state.closed {
                return None;
            }
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Owns the transfer workers' queues.
///
/// When pacing is disabled (the default), workers stay on plain `mpsc` channels
/// with zero behavioral change. When opt-in incast pacing is enabled, workers
/// use non-blocking `TransferQueue`s closed when the last `PrefillOutbox` drops.
enum WorkerQueues {
    Unpaced(Vec<mpsc::Sender<QueuedChunk>>),
    Paced(Vec<Arc<TransferQueue<QueuedChunk>>>),
}

impl WorkerQueues {
    fn len(&self) -> usize {
        match self {
            Self::Unpaced(queues) => queues.len(),
            Self::Paced(queues) => queues.len(),
        }
    }

    fn push(&self, shard: usize, queued: QueuedChunk) -> Result<(), QueuedChunk> {
        match self {
            Self::Unpaced(queues) => queues[shard].send(queued).map_err(|error| error.0),
            Self::Paced(queues) => queues[shard].push(queued),
        }
    }
}

impl Drop for WorkerQueues {
    fn drop(&mut self) {
        if let Self::Paced(queues) = self {
            for queue in queues {
                queue.close();
            }
        }
    }
}

/// A queued or executing transfer holds its room until the job is dropped.
struct QueuedChunk {
    chunk: Chunk,
    retirement: PendingChunk,
}

struct PendingChunk {
    shared: Arc<Shared>,
    room: u64,
}

impl Drop for PendingChunk {
    fn drop(&mut self) {
        // A failed worker may unwind while holding the state lock.
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(count) = state.pending_chunks.get_mut(&self.room) {
            if *count > 1 {
                *count -= 1;
            } else {
                state.pending_chunks.remove(&self.room);
            }
        }
    }
}

/// Where the forward thread hands a Prefill rank's peer its work; never
/// waits for a transfer.
///
/// A plan's remote decode is staged when the plan goes to the data plane
/// ([`PrefillOutbox::stage_remote_decode`]) and handed over by the data plane
/// once the drafter's pending round finished
/// ([`PrefillOutbox::hand_over_remote_decode`]): the KV it sends includes
/// what that round writes.
#[derive(Clone)]
pub struct PrefillOutbox {
    shared: Arc<Shared>,
    queues: Arc<WorkerQueues>,
    staged: Staged,
    /// Layerwise: the producer steps armed so far, modulo `STEP_COUNT_MAX`
    /// (the host half of `StepCounter`).
    armed_steps: Arc<Mutex<u64>>,
}

impl PrefillOutbox {
    /// A sleep releases the cache: deregister it from the transfer engine,
    /// refused while a tracked request's KV may still go out. A room no
    /// request here claimed sends nothing, so it does not hold the release.
    pub fn release_registration(&self) -> Result<(), String> {
        let mut sending: Vec<u64> = self.shared.state().tracked.iter().copied().collect();
        if !sending.is_empty() {
            sending.sort_unstable();
            return Err(format!(
                "cannot release the cache while KV sends are in flight: rooms {sending:?}"
            ));
        }
        self.shared.transport.release_regions()
    }

    /// A wake re-mapped the cache: register it again, on the same session
    /// (every write starts from this rank's own registration, so no peer
    /// holds its keys).
    pub fn restore_registration(&self) -> Result<(), String> {
        self.shared.transport.restore_regions(false)
    }

    /// Whether this rank defers the decode allocation
    /// ([`PrefillOutbox::mark_pages_held`]).
    pub fn defers_allocation(&self) -> bool {
        self.shared.deferred
    }

    /// Deferred decode allocation: the plan handed to the device carries
    /// the last chunk of these requests' prompts
    /// (`ExecutionPlan::completed_prompts`). Each holds every page it needs
    /// from now on, so its announced Decode ranks are told and may allocate
    /// its destination. Requests that ended or are not tracked are skipped.
    pub fn mark_pages_held(&self, request_ids: &[String]) {
        let mut notices = Vec::new();
        {
            let mut state = self.shared.state();
            for rid in request_ids {
                let Some(&room) = state.rooms_by_rid.get(rid) else {
                    continue;
                };
                if state.ended(room) || state.pages_held.contains_key(&room) {
                    continue;
                }
                state.pages_held.insert(room, Instant::now());
                notices.extend(
                    state
                        .announced
                        .get(&room)
                        .into_iter()
                        .flatten()
                        .filter_map(|session| state.route_of(session))
                        .map(|route| (route, room)),
                );
            }
        }
        for (route, room) in notices {
            self.shared.notify(
                route,
                &StatusMessage::bare(room, TransferPoll::Bootstrapped, self.shared.status_rank),
            );
        }
    }

    /// Whether prefill chunks stream their KV layerwise.
    pub fn streams_layerwise(&self) -> bool {
        self.shared.layerwise.is_some()
    }

    /// Stage a plan's remote decode: the prompts whose KV goes out now.
    pub fn stage_remote_decode(&self, rows: BatchRows) -> Result<(), String> {
        self.staged.stage(rows)
    }

    /// Whether a staged remote decode still waits to be handed over.
    pub fn remote_decode_pending(&self) -> bool {
        self.staged.is_pending()
    }

    /// The staged remote decode's device prerequisites are met: send each
    /// prompt's KV to its destinations (`HostPrefillPeer.execute`). A room
    /// that streams layerwise already sends; it only gets its bootstrap
    /// payload.
    pub fn hand_over_remote_decode(&self) -> Result<(), String> {
        let rows = self.staged.take()?;
        for (index, rid) in rows.request_ids.iter().enumerate() {
            let Some(room) = self.shared.state().rooms_by_rid.get(rid).copied() else {
                continue;
            };
            let token = *rows
                .decode_input_ids
                .get(index)
                .ok_or("a remote decode row has no first token")?;
            if token < 0 {
                return Err("Cache-transfer bootstrap token is unavailable".to_owned());
            }
            let spec_candidate_ids = rows
                .spec_candidate_ids
                .get(index)
                .filter(|ids| !ids.is_empty())
                .cloned();
            let source = {
                let mut state = self.shared.state();
                if self.shared.metrics.is_some() && state.rooms_by_rid.get(rid) == Some(&room) {
                    state
                        .handoff_started
                        .entry(room)
                        .or_insert_with(Instant::now);
                }
                let destinations = state.destinations.get(&room).map_or(&[][..], Vec::as_slice);
                if destinations.is_empty() {
                    drop(state);
                    self.send_unplanned(rid, room)?;
                    continue;
                }
                let windows: Vec<&Manifest> = destinations
                    .iter()
                    .filter_map(|destination| destination.manifest.as_deref())
                    .collect();
                match windows.first() {
                    Some(window) if !state.layerwise_rooms.contains(&room) => {
                        same_prompt_window(&windows)?;
                        Some(Arc::new(
                            build_manifest(
                                &rows.tables,
                                &self.shared.layout.local,
                                index,
                                window.prefix_len,
                                window.prompt_len,
                                window.state_prefix_cached,
                            )
                            .map_err(|error| error.0)?,
                        ))
                    }
                    _ => None,
                }
            };
            self.send(rid, room, i64::from(token), spec_candidate_ids, source);
        }
        Ok(())
    }

    /// Layerwise streaming: arm one chunk per extend row of the forward the
    /// plan launches whose request has a destination, ahead of the forward
    /// (`HostPrefillPeer.prepare_prefill`). Every row is planned before any
    /// is armed, and the forward's producer steps are counted once.
    pub fn arm_layerwise(&self, forward: &BatchRows) -> Result<(), String> {
        let Some(layerwise) = &self.shared.layerwise else {
            return Ok(());
        };
        if forward.num_extends == 0 {
            return Ok(());
        }
        let chunks = layerwise_chunks(&self.shared.state(), &self.shared.layout.local, forward)?;
        // The attention backends record one producer range per forward, even
        // when its chunk completes no block.
        let step_count = layerwise.fields_by_step.len() as u64;
        let begin = {
            let mut armed = self.armed_steps.lock().expect("the step lock is poisoned");
            let begin = *armed;
            *armed = (begin + step_count) % STEP_COUNT_MAX;
            begin
        };
        let targets = interval_targets(begin, step_count, layerwise.interval.max(1) as u64);
        for chunk in chunks {
            self.send_layerwise(chunk, targets.clone());
        }
        Ok(())
    }

    /// A request's KV is written: send it to its destinations
    /// (`add_transfer_request`), or, for a room streaming layerwise, give its
    /// final chunk the bootstrap payload.
    fn send(
        &self,
        rid: &str,
        room: u64,
        bootstrap_token: i64,
        spec_candidate_ids: Option<Vec<i32>>,
        source: Option<Arc<Manifest>>,
    ) {
        {
            let mut state = self.shared.state();
            if state.layerwise_rooms.contains(&room) {
                // Its KV already streams: only its final report waits on this.
                if !state.ended(room) {
                    state
                        .prefill_metadata
                        .insert(room, (bootstrap_token, spec_candidate_ids));
                    self.shared.metadata_ready.notify_all();
                    drop(state);
                    tracing::debug!(
                        rid,
                        room,
                        "bootstrap metadata ready for final layerwise chunk"
                    );
                }
                return;
            }
        }
        tracing::debug!(
            rid,
            room,
            prefix_tokens = source.as_ref().map(|m| m.prefix_len),
            prompt_tokens = source.as_ref().map(|m| m.prompt_len),
            "submitting full KV transfer"
        );
        self.enqueue(
            rid,
            Chunk::Full {
                room,
                source,
                bootstrap_token,
                spec_candidate_ids,
                enqueued_at: Instant::now(),
            },
        );
    }

    /// Layerwise streaming: queue one armed chunk of `room`'s request; its
    /// intervals are complete at `target_steps`.
    fn send_layerwise(&self, chunk: LayerwiseChunk, target_steps: Vec<u64>) {
        {
            let mut state = self.shared.state();
            if state.ended(chunk.room) {
                return;
            }
            state.layerwise_rooms.insert(chunk.room);
        }
        tracing::debug!(
            rid = chunk.rid,
            room = chunk.room,
            final_chunk = chunk.final_window.is_some(),
            "submitting layerwise KV chunk"
        );
        self.enqueue(
            &chunk.rid,
            Chunk::Layerwise {
                room: chunk.room,
                selection: Arc::new(chunk.selection),
                target_steps,
                final_window: chunk.final_window,
            },
        );
    }

    /// Queue `chunk` on the worker its destinations shard to: one room's
    /// chunks always reach the same worker, in order.
    fn enqueue(&self, rid: &str, chunk: Chunk) {
        let room = chunk.room();
        let (shard, queued) = {
            let mut state = self.shared.state();
            if state.ended(room) {
                tracing::debug!(rid, room, "the room already failed or ended");
                return;
            }
            let Some(destinations) = state.destinations.get(&room) else {
                // A dummy rank already succeeded, or the room was dropped.
                return;
            };
            let ports: u64 = destinations
                .iter()
                .filter_map(|destination| state.registrations.get(&destination.cache_id))
                .filter_map(|registration| wire::session_port(&registration.session_id))
                .sum();
            *state.pending_chunks.entry(room).or_default() += 1;
            let queued = QueuedChunk {
                chunk,
                retirement: PendingChunk {
                    shared: self.shared.clone(),
                    room,
                },
            };
            ((ports % self.queues.len() as u64) as usize, queued)
        };
        let final_transfer = queued.chunk.final_transfer();
        if self.queues.push(shard, queued).is_err() {
            self.shared
                .abort_room(room, "the PD transfer workers stopped");
        } else if let Some((window, pages)) = final_transfer {
            tracing::info!(
                rid,
                bootstrap_room = room,
                rank = self.shared.status_rank,
                start_idx = window.start,
                end_idx = window.end,
                pages,
                "event=ts_prefill_kv_transfer_queued"
            );
        }
    }

    /// A request reached its remote decode with no destination on record:
    /// fine for a room that already failed or ended, a broken invariant
    /// otherwise.
    fn send_unplanned(&self, rid: &str, room: u64) -> Result<(), String> {
        if self.shared.state().ended(room) {
            return Ok(());
        }
        Err(format!(
            "Cache-transfer destination metadata is unavailable for {rid} (room {room})"
        ))
    }
}

#[derive(Debug)]
struct LayerwiseChunk {
    rid: String,
    room: u64,
    selection: Selection,
    final_window: Option<Range<i64>>,
}

/// One forward's layerwise chunks: for each extend row whose request has a
/// destination, the blocks its chunk makes ready and whether it ends the
/// prompt. A room's first chunk also carries the blocks this rank found in
/// its cache that the Decode rank still needs; later ones start at their
/// own boundary, so nothing goes twice. A chunk that completes no block is
/// skipped, but for the prompt's last.
fn layerwise_chunks(
    state: &State,
    layout: &Contract,
    forward: &BatchRows,
) -> Result<Vec<LayerwiseChunk>, String> {
    let mut chunks = Vec::new();
    for index in 0..forward.num_extends {
        let rid = &forward.request_ids[index];
        let Some(&room) = state.rooms_by_rid.get(rid) else {
            continue;
        };
        let windows: Vec<&Manifest> = state
            .destinations
            .get(&room)
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .filter_map(|destination| destination.manifest.as_deref())
            .collect();
        // A dummy-only room completes after the forward like any other.
        let Some(window) = windows.first() else {
            continue;
        };
        same_prompt_window(&windows)?;
        let chunk_begin = i64::from(forward.extend_prefix_lens[index]);
        let chunk_end = chunk_begin + i64::from(forward.input_lengths[index]);
        if chunk_end > window.prompt_len {
            return Err(
                "Cache-transfer Prefill chunk extends past Decode's prompt manifest".to_owned(),
            );
        }
        let is_last = chunk_end == window.prompt_len;
        let mut selection_start = chunk_begin;
        if !state.layerwise_rooms.contains(&room) {
            selection_start = selection_start.min(window.prefix_len);
        }
        let selection = build_selection(
            &forward.tables,
            layout,
            index,
            window.prefix_len,
            window.prompt_len,
            selection_start,
            chunk_end,
            window.state_prefix_cached,
        )
        .map_err(|error| error.0)?;
        if !is_last
            && selection
                .groups
                .iter()
                .all(|group| group.source_block_ids.is_empty())
        {
            continue;
        }
        let final_window = is_last.then_some(selection_start.max(window.prefix_len)..chunk_end);
        chunks.push(LayerwiseChunk {
            rid: rid.clone(),
            room,
            selection,
            final_window,
        });
    }
    Ok(chunks)
}

/// The producer step each transfer interval of a forward is complete at,
/// for a forward of `step_count` steps after the first `begin`: its last.
fn interval_targets(begin: u64, step_count: u64, interval: u64) -> Vec<u64> {
    (0..step_count)
        .step_by(interval as usize)
        .map(|first| (begin + (first + interval).min(step_count) - 1) % STEP_COUNT_MAX)
        .collect()
}

/// Every destination of a room describes the same prompt window.
fn same_prompt_window(windows: &[&Manifest]) -> Result<(), String> {
    let Some(first) = windows.first() else {
        return Ok(());
    };
    if windows.iter().any(|other| {
        other.prefix_len != first.prefix_len
            || other.prompt_len != first.prompt_len
            || other.state_prefix_cached != first.state_prefix_cached
    }) {
        return Err("Cache-transfer destinations disagree on the prompt window".to_owned());
    }
    Ok(())
}

/// One request's transfer as the scheduling loop tracks it.
struct Sender {
    room: u64,
    started: Instant,
    local: TransferPoll,
    concluded: Option<TransferPoll>,
    draining: Option<Draining>,
}

/// A Prefill rank's PD transfer peer.
pub struct PrefillPeer {
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    bootstrap_timeout: Duration,
    /// Tracked requests, in registration order (every replica member
    /// registers the same requests in the same order).
    order: Vec<String>,
    senders: HashMap<String, Sender>,
    /// Active (including draining) rooms owned by `senders`, maintained only
    /// on the scheduling loop thread for replica-identical admission checks.
    active_rooms: HashMap<u64, String>,
    stall_logged_at: Option<Instant>,
    drain_logged_at: Option<Instant>,
    timeout_logged: bool,
}

impl PrefillPeer {
    /// Start the transfer engine, register the cache, open the control
    /// socket, start the threads and register with the bootstrap server.
    pub fn start(config: PrefillConfig) -> Result<(Self, PrefillOutbox), StartError> {
        let incast = IncastConfig::from_env()?;
        if config.status_rank == 0 {
            tracing::info!(
                enabled = incast.pace_gbytes_per_sec > 0.0,
                pace_gbytes_per_sec = incast.pace_gbytes_per_sec,
                min_stagger_us = incast.min_stagger_us,
                "CachePD full-transfer incast pacing configured"
            );
        }
        let (incoming, messages) = mpsc::channel();
        let transport = Transport::start(&config.peer, incoming)?;
        let port = transport.sockets.port();
        let interval_fields = config
            .layerwise
            .as_ref()
            .map(Layerwise::interval_fields)
            .unwrap_or_default();
        let worker_count = config.transfer_workers.max(1);
        let paced_queues: Option<Vec<Arc<TransferQueue<QueuedChunk>>>> =
            incast.is_enabled().then(|| {
                (0..worker_count)
                    .map(|_| Arc::new(TransferQueue::new()))
                    .collect()
            });
        let transfer_queues: Vec<Weak<TransferQueue<QueuedChunk>>> = paced_queues
            .as_ref()
            .map(|queues| queues.iter().map(Arc::downgrade).collect())
            .unwrap_or_default();
        let shared = Arc::new(Shared {
            transport,
            layout: config.layout,
            state: Mutex::new(State::default()),
            status_rank: config.status_rank,
            failed_session_ttl: config.failed_session_ttl,
            metrics: config.peer.metrics.clone(),
            layerwise: config.layerwise,
            deferred: config.bootstrap_payload["decode_allocation_policy"] == "deferred",
            interval_fields,
            metadata_ready: Condvar::new(),
            incast,
            transfer_queues,
        });
        let stop = Arc::new(AtomicBool::new(false));
        {
            let shared = shared.clone();
            let stop = stop.clone();
            let unclaimed_ttl = config.bootstrap_timeout;
            thread::Builder::new()
                .name("ts-pd-bootstrap".to_owned())
                .spawn(move || {
                    let mut swept = Instant::now();
                    loop {
                        match messages.recv_timeout(SOCKET_POLL) {
                            Ok(frames) => shared.handle(&frames),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if stop.load(Ordering::Relaxed) {
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                        if swept.elapsed() >= SOCKET_POLL {
                            swept = Instant::now();
                            shared.drop_unclaimed(unclaimed_ttl);
                        }
                        shared.flush_registrations();
                        shared.flush_cancellations();
                    }
                })?;
        }
        let worker_queues = if let Some(queues) = paced_queues {
            let worker_queues = Arc::new(WorkerQueues::Paced(queues));
            if let WorkerQueues::Paced(queues) = worker_queues.as_ref() {
                for (index, queue) in queues.iter().enumerate() {
                    let queue = queue.clone();
                    let shared = shared.clone();
                    thread::Builder::new()
                        .name(format!("ts-pd-transfer-{index}"))
                        .spawn(move || shared.run_paced_worker(&queue))?;
                }
            }
            worker_queues
        } else {
            let mut senders = Vec::with_capacity(worker_count);
            for index in 0..worker_count {
                let (sender, receiver) = mpsc::channel();
                let shared = shared.clone();
                thread::Builder::new()
                    .name(format!("ts-pd-transfer-{index}"))
                    .spawn(move || shared.run_worker(&receiver))?;
                senders.push(sender);
            }
            Arc::new(WorkerQueues::Unpaced(senders))
        };

        let mut payload = config.bootstrap_payload.clone();
        payload["rank_port"] = port.into();
        match http::put_json(&config.bootstrap_url, &payload, Duration::from_secs(5)) {
            Ok(()) => tracing::debug!("registered with the bootstrap server"),
            Err(error) => tracing::error!(
                url = config.bootstrap_url,
                error,
                "the Prefill rank failed to register with the bootstrap server"
            ),
        }
        let outbox = PrefillOutbox {
            shared: shared.clone(),
            queues: worker_queues,
            staged: Staged::default(),
            armed_steps: Arc::new(Mutex::new(0)),
        };
        Ok((
            Self {
                shared,
                stop,
                bootstrap_timeout: config.bootstrap_timeout,
                order: Vec::new(),
                senders: HashMap::new(),
                active_rooms: HashMap::new(),
                stall_logged_at: None,
                drain_logged_at: None,
                timeout_logged: false,
            },
            outbox,
        ))
    }

    /// The control socket's port.
    pub fn port(&self) -> u16 {
        self.shared.transport.sockets.port()
    }

    /// EPD, the first stage of a multimodal Prefill node: a receiver of the
    /// encode nodes' embeddings, over this peer's transfer engine.
    pub fn embedding_receiver(
        &self,
        config: crate::epd::receiver::ReceiverConfig,
    ) -> Result<crate::epd::receiver::Receiver, StartError> {
        crate::epd::receiver::Receiver::start(config, self.shared.transport.clone())
    }

    /// The transfer engine's session id.
    pub fn session_id(&self) -> String {
        self.shared.transport.session_id()
    }

    /// Report requests whose destination allocation has stalled. Deferred
    /// requests start waiting only once they hold all their prompt pages.
    fn log_stalls(&mut self, polls: &[i64], waits: &[Option<Instant>]) {
        let now = Instant::now();
        if self
            .stall_logged_at
            .is_some_and(|at| now - at < BOOTSTRAP_STALL)
        {
            return;
        }
        let mut stalled = Vec::new();
        for ((rid, &poll), &since) in self.order.iter().zip(polls).zip(waits) {
            if poll != TransferPoll::Bootstrapping as i64 {
                continue;
            }
            let Some(age) = since
                .map(|since| now - since)
                .filter(|&age| age >= BOOTSTRAP_STALL)
            else {
                continue;
            };
            let sender = &self.senders[rid];
            stalled.push(format!(
                "{rid}(room={}, age={:.0}s)",
                sender.room,
                age.as_secs_f64()
            ));
            if stalled.len() == 8 {
                break;
            }
        }
        if !stalled.is_empty() {
            self.stall_logged_at = Some(now);
            let what = if self.shared.deferred {
                "requests still waiting for their decode allocation"
            } else {
                "requests still bootstrapping"
            };
            tracing::warn!(?stalled, "{what}");
        }
    }

    fn forget(&mut self, rid: &str) {
        let Some(sender) = self.senders.remove(rid) else {
            return;
        };
        self.active_rooms.remove(&sender.room);
        self.order.retain(|tracked| tracked != rid);
        let mut state = self.shared.state();
        state.clear(sender.room);
        state.rooms_by_rid.remove(rid);
    }
}

impl Drop for PrefillPeer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl TransferPeer for PrefillPeer {
    fn register(&mut self, rid: &str, bootstrap: &BootstrapInfo) -> Result<(), PdError> {
        let room = bootstrap.room;
        if self.senders.contains_key(rid) {
            return Err(PdError::Peer(format!(
                "request {rid} is already registered with the Prefill transfer peer"
            )));
        }
        if let Some(existing) = self.active_rooms.get(&room) {
            return Err(PdError::Peer(format!(
                "bootstrap room {room} for request {rid} is already active for request {existing}"
            )));
        }
        {
            let mut state = self.shared.state();
            state.cached_tokens.remove(&room);
            state.bootstrap_logprobs.remove(&room);
            state.bootstrap_topk_rows.remove(&room);
            state.rooms.update(room, TransferPoll::Bootstrapping);
            if state.cancelled.contains_key(&room) {
                state.rooms.update(room, TransferPoll::Failed);
            }
            // Claimed: its pre-allocations, or its failure, are this
            // request's now.
            state.unclaimed.remove(&room);
            state.tracked.insert(room);
            state.rooms_by_rid.insert(rid.to_owned(), room);
        }
        self.senders.insert(
            rid.to_owned(),
            Sender {
                room,
                started: Instant::now(),
                local: TransferPoll::Bootstrapping,
                concluded: None,
                draining: None,
            },
        );
        self.order.push(rid.to_owned());
        self.active_rooms.insert(room, rid.to_owned());
        Ok(())
    }

    fn poll(&mut self, mesh: &mut Mesh, replica: &Group) -> Result<Vec<PdEvent>, PdError> {
        if self.order.is_empty() {
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let deferred = self.shared.deferred;
        let mut polls = Vec::with_capacity(self.order.len());
        let mut waits = Vec::with_capacity(self.order.len());
        {
            let mut state = self.shared.state();
            for rid in &self.order {
                let sender = self.senders.get_mut(rid).expect("tracked");
                let since = if deferred {
                    state.pages_held.get(&sender.room).copied()
                } else {
                    Some(sender.started)
                };
                let poll = match sender.concluded {
                    Some(poll) => poll,
                    None => match state.rooms.get(sender.room).unwrap_or(TransferPoll::Failed) {
                        status @ (TransferPoll::Success | TransferPoll::Failed) => {
                            sender.concluded = Some(status);
                            status
                        }
                        TransferPoll::Bootstrapping
                            if since.is_some_and(|since| now - since >= self.bootstrap_timeout) =>
                        {
                            let elapsed = since.map_or(0.0, |since| (now - since).as_secs_f64());
                            if !self.timeout_logged {
                                self.timeout_logged = true;
                                tracing::warn!(
                                    "Some requests timed out waiting for their decode cache \
                                     manifest. Raise TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT \
                                     if a longer TTFT is acceptable."
                                );
                            }
                            // The room's abort below replaces this reason.
                            state.rooms.record_failure(
                                sender.room,
                                format!(
                                    "Request {} timed out after {elapsed:.1}s in \
                                     TransferPoll.Bootstrapping",
                                    sender.room
                                ),
                            );
                            if let Some(metrics) = &self.shared.metrics {
                                metrics.record_timeout("bootstrapping");
                            }
                            state.handshake_failures.insert(sender.room);
                            sender.concluded = Some(TransferPoll::Failed);
                            TransferPoll::Failed
                        }
                        status => status,
                    },
                };
                polls.push(poll as i64);
                waits.push(since);
            }
        }
        let agreed = if replica.size() > 1 {
            mesh.all_reduce(replica, &polls, Reduce::Min)?
        } else {
            polls
        };
        self.log_stalls(&agreed, &waits);

        // A failure on any rank cancels work on every rank. The status alone
        // is not a source-page fence: queued or executing writes must retire
        // everywhere before the scheduler can release the request's pages.
        for (rid, &poll) in self.order.iter().zip(&agreed) {
            if TransferPoll::from_wire(poll) == Some(TransferPoll::Failed) {
                let sender = self.senders.get_mut(rid).expect("tracked");
                sender.concluded = Some(TransferPoll::Failed);
                if self.shared.state().rooms.get(sender.room) != Some(TransferPoll::Failed) {
                    // The detecting rank already counted its local error or
                    // timeout. Replica convergence only cancels remaining work.
                    self.shared
                        .cancel_room(sender.room, "replica transfer failed");
                }
            }
        }
        let has_terminal = agreed.iter().any(|&poll| {
            matches!(
                TransferPoll::from_wire(poll),
                Some(TransferPoll::Success | TransferPoll::Failed)
            )
        });
        let agreement = {
            let state = self.shared.state();
            let mut fields: Vec<i64> = self
                .order
                .iter()
                .map(|rid| i64::from(!state.pending_chunks.contains_key(&self.senders[rid].room)))
                .collect();
            // A follower can be the only rank to see a handshake rejection.
            // The agreed status determines which rooms carry a cause on the
            // retirement collective, even while their writes are draining.
            if has_terminal {
                for (rid, poll) in self.order.iter().zip(&agreed) {
                    let sender = &self.senders[rid];
                    if *poll == TransferPoll::Failed as i64 {
                        fields.push(i64::from(!state.handshake_failures.contains(&sender.room)));
                    }
                }
            }
            fields
        };
        let agreement = if replica.size() > 1 && has_terminal {
            mesh.all_reduce(replica, &agreement, Reduce::Min)?
        } else {
            agreement
        };
        let (retired, causes) = agreement.split_at(self.order.len());
        let mut causes = causes.iter();

        let mut events = Vec::new();
        let mut ended = Vec::new();
        for ((rid, &poll), &retired) in self.order.iter().zip(&agreed).zip(retired) {
            let sender = self.senders.get_mut(rid).expect("tracked");
            let poll = TransferPoll::from_wire(poll).unwrap_or(TransferPoll::Failed);
            if sender.local == TransferPoll::Bootstrapping && poll == TransferPoll::Bootstrapped {
                sender.local = TransferPoll::Bootstrapped;
                events.push(if deferred {
                    PdEvent::DestinationReady(rid.clone())
                } else {
                    PdEvent::Bootstrapped(rid.clone())
                });
            } else if poll == TransferPoll::Failed {
                let handshake_failed = *causes.next().expect("one cause per agreed failure") == 0;
                if sender.local != TransferPoll::Failed {
                    if replica.index() == 0 {
                        if let Some(metrics) = &self.shared.metrics {
                            let outcome = if handshake_failed {
                                "handshake_failed"
                            } else {
                                "failed"
                            };
                            metrics.record_handoff(outcome);
                        }
                    }
                    sender.local = TransferPoll::Failed;
                    sender.draining = Some(Draining {
                        rid: rid.clone(),
                        room: sender.room,
                        since: now,
                    });
                    let reason = self
                        .shared
                        .state()
                        .rooms
                        .failure(sender.room)
                        .map(str::to_owned);
                    tracing::warn!(rid, room = sender.room, reason, "KV transfer failed");
                    events.push(PdEvent::Failed(rid.clone()));
                }
                if retired != 0 {
                    events.push(PdEvent::Stopped(rid.clone()));
                    ended.push(rid.clone());
                }
            } else if sender.local == TransferPoll::Bootstrapped
                && poll == TransferPoll::Success
                && retired != 0
            {
                if replica.index() == 0 {
                    if let Some(metrics) = &self.shared.metrics {
                        metrics.record_handoff("success");
                        let started = self
                            .shared
                            .state()
                            .handoff_started
                            .get(&sender.room)
                            .copied();
                        if let Some(started) = started {
                            metrics.observe_prefill_handoff(started.elapsed().as_secs_f64());
                        }
                    }
                }
                sender.local = TransferPoll::Success;
                events.push(PdEvent::Succeeded(rid.clone()));
                ended.push(rid.clone());
            }
        }
        for rid in ended {
            self.forget(&rid);
        }
        let stalled = stalled_drains(
            self.order
                .iter()
                .filter_map(|rid| self.senders[rid].draining.as_ref()),
            &mut self.drain_logged_at,
            now,
        );
        if !stalled.is_empty() {
            self.shared
                .transport
                .report_retirement_stall("pd_send", &stalled);
        }
        Ok(events)
    }

    fn has_in_flight(&self) -> bool {
        !self.order.is_empty()
    }

    fn has_room(&self, room: u64) -> bool {
        self.active_rooms.contains_key(&room)
    }

    fn cancel(&mut self, rid: &str) {
        if let Some(sender) = self.senders.get_mut(rid) {
            sender.concluded = Some(TransferPoll::Failed);
            self.shared.state().cancel_room(sender.room, None);
            self.shared
                .cancel_room(sender.room, "Prefill request cancelled");
        }
    }

    fn abort_room(&mut self, rid: &str, room: u64) {
        if let Some(existing) = self
            .active_rooms
            .get(&room)
            .filter(|existing| existing.as_str() != rid)
        {
            tracing::warn!(
                rid,
                room,
                existing,
                "ignoring abort_room for a room owned by another active request"
            );
            return;
        }
        self.shared.abort_room(
            room,
            &format!("EPD: prefill aborted request {rid} (embedding receive timed out)"),
        );
    }

    fn record_usage(
        &mut self,
        rid: &str,
        cached_tokens: i64,
        bootstrap_logprob: Option<f64>,
        bootstrap_topk_row: Option<&[u8]>,
    ) {
        let Some(sender) = self.senders.get(rid) else {
            return;
        };
        let mut state = self.shared.state();
        if state.ended(sender.room) {
            return;
        }
        state.cached_tokens.insert(sender.room, cached_tokens);
        if let Some(logprob) = bootstrap_logprob {
            state.bootstrap_logprobs.insert(sender.room, logprob);
        }
        if let Some(row) = bootstrap_topk_row {
            state.bootstrap_topk_rows.insert(sender.room, row.to_vec());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_readiness_is_strict_and_survives_the_wrap() {
        assert!(!step_ready(0, 0));
        assert!(!step_ready(STEP_COUNT_MAX - 1, 0));
        assert!(step_ready(1, 0));
        assert!(step_ready(0, STEP_COUNT_MAX - 1));
    }

    #[test]
    fn unclaimed_rooms_expire_and_their_decode_ranks_are_told() {
        let mut state = State::default();
        let layout =
            Contract::from_wire(crate::layout::contract::tests::wire().as_bytes()).unwrap();
        state.registrations.insert(
            "s0".to_owned(),
            Registration {
                endpoint: "decode".to_owned(),
                port: 7,
                cache_id: "s0".to_owned(),
                session_id: "decode:7000".to_owned(),
                decode_tp_size: 1,
                decode_tp_rank: 0,
                arena_base: 0x1000,
                layout: Arc::new(layout),
                planned: Arc::new(PlannedRegistration {
                    fragments: Vec::new(),
                    owner_filters: Default::default(),
                    is_dummy: false,
                    expected_decode_ranks: BTreeSet::from([0]),
                    sender_index: 0,
                    sender_count: 1,
                }),
            },
        );
        let destination = || {
            vec![Destination {
                cache_id: "s0".to_owned(),
                manifest: Some(Arc::new(Manifest {
                    groups: Vec::new(),
                    prefix_len: 0,
                    prompt_len: 1,
                    state_prefix_cached: false,
                })),
            }]
        };
        // Pre-allocated by a Decode rank; its request never registers here.
        state.destinations.insert(1, destination());
        state.touch(1);
        // Failed here before any request claimed it (an EPD timeout): its
        // destinations were told then.
        state.rooms.update(2, TransferPoll::Failed);
        state.touch(2);
        // A request's room never expires.
        state.tracked.insert(3);
        state.destinations.insert(3, destination());
        state.touch(3);

        assert_eq!(
            state.take_unclaimed(Duration::from_secs(60)),
            (Vec::new(), Vec::new())
        );
        let (expired, notices) = state.take_unclaimed(Duration::ZERO);
        assert_eq!(expired, [1, 2]);
        assert_eq!(notices, [(("decode".to_owned(), 7), 1)]);
        assert!(state.unclaimed.is_empty());
        assert!(!state.destinations.contains_key(&1));
        assert_eq!(state.rooms.get(2), None);
        assert!(state.destinations.contains_key(&3));
    }

    /// A history group of 2-token blocks and two state groups.
    fn grouped_layout() -> Contract {
        let group = |id: &str| serde_json::json!({"group_id": id, "cache_blocks_per_lcm_block": 1, "page_count": 32});
        let field = |group: &str, field: &str, offset: i64| {
            serde_json::json!({"group_id": group, "field_id": field, "plane_id": "p0",
                               "shape": [4], "dtype": "bfloat16", "field_offset_bytes": offset,
                               "page_stride_bytes": 32})
        };
        let state = |id: &str| {
            serde_json::json!({"group_id": id, "attn_kind": "state", "replayable": false,
                               "transfer_policy": "latest_snapshot", "shard_count": 1})
        };
        let wire = serde_json::json!({
            "plan": {
                "prefix_granularity": 2,
                "lcm_block_bytes": 32,
                "num_lcm_blocks": 31,
                "groups": [group("history"), group("state-a"), group("state-b")],
                "planes": [{"plane_id": "p0", "bytes_per_lcm_block": 32, "arena_offset_bytes": 0}],
                "fields": [field("history", "layer.0.kv", 0), field("state-a", "layer.2.state", 8),
                           field("state-b", "layer.4.state", 16)],
                "resident_block_bytes": null
            },
            "group_specs": [
                {"group_id": "history", "attn_kind": "full_history", "rows_per_page": 2,
                 "entry_stride_tokens": 1, "replayable": false, "transfer_policy": "full_suffix",
                 "shard_count": 1},
                state("state-a"),
                state("state-b")
            ],
            "transfer_schema": {"fields": []},
            "field_addresses": null
        });
        Contract::from_wire(wire.to_string().as_bytes()).unwrap()
    }

    /// `rid`'s room `room`, pre-allocated by one Decode rank whose manifest
    /// spans `prefix..prompt`.
    fn destined(state: &mut State, rid: &str, room: u64, prefix: i64, prompt: i64) {
        state.rooms_by_rid.insert(rid.to_owned(), room);
        state.destinations.insert(
            room,
            vec![Destination {
                cache_id: "decode:7000".to_owned(),
                manifest: Some(Arc::new(Manifest {
                    groups: Vec::new(),
                    prefix_len: prefix,
                    prompt_len: prompt,
                    state_prefix_cached: false,
                })),
            }],
        );
    }

    fn chunk_forward(rows: &[(&str, i32, i32)], tables: &[(&str, Vec<Vec<i64>>)]) -> BatchRows {
        BatchRows {
            request_ids: rows.iter().map(|row| row.0.to_owned()).collect(),
            extend_prefix_lens: rows.iter().map(|row| row.1).collect(),
            input_lengths: rows.iter().map(|row| row.2).collect(),
            num_extends: rows.len(),
            tables: tables
                .iter()
                .map(|(group, rows)| {
                    let columns = rows[0].len();
                    (
                        (*group).to_owned(),
                        crate::layout::manifest::BlockTable::from_rows(rows, columns),
                    )
                })
                .collect(),
            ..BatchRows::default()
        }
    }

    #[test]
    fn a_forward_arms_a_chunk_per_destined_row_only_when_every_row_plans() {
        let layout = grouped_layout();
        let mut state = State::default();
        destined(&mut state, "request-0", 9, 0, 4);
        destined(&mut state, "request-1", 10, 0, 4);
        let mut tables = vec![
            ("history", vec![vec![1, 2], vec![3, 4]]),
            ("state-a", vec![vec![5, 6], vec![7, 8]]),
            ("state-b", vec![vec![9, 10], vec![11, 12]]),
        ];
        let rows = [
            ("request-0", 0, 4),
            ("request-1", 0, 4),
            ("untracked", 0, 4),
        ];
        let chunks = layerwise_chunks(&state, &layout, &chunk_forward(&rows, &tables)).unwrap();
        let armed: Vec<(&str, u64, bool, Vec<i64>)> = chunks
            .iter()
            .map(|chunk| {
                (
                    chunk.rid.as_str(),
                    chunk.room,
                    chunk.final_window.is_some(),
                    chunk.selection.groups[1].source_block_ids.clone(),
                )
            })
            .collect();
        // The whole prompt in one chunk: the state groups' live slots go too.
        assert_eq!(
            armed,
            [
                ("request-0", 9, true, vec![6]),
                ("request-1", 10, true, vec![8])
            ]
        );
        // A later bad row refuses the whole forward.
        tables[0].1[1][0] = 0;
        let error = layerwise_chunks(&state, &layout, &chunk_forward(&rows, &tables)).unwrap_err();
        assert!(error.contains("invalid block ID"), "{error}");
    }

    #[test]
    fn a_rooms_first_chunk_carries_a_deeper_prefill_cache_hit() {
        let layout = grouped_layout();
        let mut state = State::default();
        // Decode holds 2 tokens of the 9-token prompt; this rank's cache 4.
        destined(&mut state, "request-0", 9, 2, 9);
        let tables = [
            ("history", vec![vec![1, 2, 3, 4, 5]]),
            ("state-a", vec![vec![6, 7]]),
            ("state-b", vec![vec![11, 12]]),
        ];
        let history = |state: &State, begin, length| {
            let forward = chunk_forward(&[("request-0", begin, length)], &tables);
            let chunk = layerwise_chunks(state, &layout, &forward)
                .unwrap()
                .pop()
                .unwrap();
            let group = chunk.selection.groups[0].clone();
            (
                chunk.final_window,
                group.source_block_ids,
                group.destination_positions,
            )
        };
        // The first chunk, [4, 7), also sends the history blocks of [2, 4)
        // Decode lacks.
        assert_eq!(history(&state, 4, 3), (None, vec![2, 3], vec![0, 1]));
        state.layerwise_rooms.insert(9);
        // The last starts at its own boundary.
        assert_eq!(history(&state, 7, 2), (Some(7..9), vec![4, 5], vec![2, 3]));
    }

    #[test]
    fn each_interval_completes_at_its_last_producer_step() {
        assert_eq!(interval_targets(0, 5, 2), [1, 3, 4]);
        // Every forward counts its whole range: the next starts after it.
        assert_eq!(interval_targets(0, 3, 1), [0, 1, 2]);
        assert_eq!(interval_targets(3, 3, 1), [3, 4, 5]);
        assert_eq!(
            interval_targets(STEP_COUNT_MAX - 1, 2, 1),
            [STEP_COUNT_MAX - 1, 0]
        );
    }

    #[test]
    fn cancellation_ack_waits_for_the_last_pending_chunk() {
        let mut state = State::default();
        let key = (4, "cache".to_owned());
        let route = ("decode".to_owned(), 7000);
        state.cancel_room(4, Some("cache"));
        state
            .cancellation_replies
            .insert(key.clone(), route.clone());
        state.pending_chunks.insert(4, 2);
        assert!(state.take_cancellation_replies().is_empty());
        *state.pending_chunks.get_mut(&4).unwrap() -= 1;
        assert!(state.take_cancellation_replies().is_empty());
        state.pending_chunks.remove(&4);
        assert_eq!(state.take_cancellation_replies(), [(key, route)]);
        assert!(state.take_cancellation_replies().is_empty());
    }

    #[test]
    fn uncertain_writes_never_acknowledge_cancellation() {
        let mut state = State::default();
        let key = (5, "cache".to_owned());
        state.cancel_room(5, Some("cache"));
        state
            .cancellation_replies
            .insert(key.clone(), ("decode".to_owned(), 7000));
        state.uncertain.insert(5);
        state.pending_chunks.insert(5, 1);
        assert!(state.take_cancellation_replies().is_empty());
        state.pending_chunks.remove(&5);
        assert!(state.take_cancellation_replies().is_empty());
        state.clear(5);
        assert!(state.take_cancellation_replies().is_empty());
        assert!(state.cancellation_replies.contains_key(&key));
    }

    #[test]
    fn pd_incast_stagger_is_opt_in_and_multi_sender_only() {
        let disabled_default = IncastConfig::default();
        let enabled = IncastConfig {
            pace_gbytes_per_sec: 6.0,
            min_stagger_us: DEFAULT_INCAST_MIN_STAGGER_US,
        };
        let big_span = Copy::Spans {
            sources: vec![0; 512],
            destinations: vec![0; 512],
            lengths: vec![256; 512],
        };
        let tiny_span = Copy::Spans {
            sources: vec![0; 16],
            destinations: vec![0; 16],
            lengths: vec![256; 16],
        };

        // Disabled by default (opt-in only: zero overhead when unset).
        assert_eq!(
            compute_pd_incast_stagger(0, 3, 8, std::slice::from_ref(&big_span), disabled_default),
            Duration::ZERO
        );
        // Disabled for single-sender routes (e.g. replicated KV / MLA, equal TP, fan-out) even when enabled.
        for room in 0..8u64 {
            assert_eq!(
                compute_pd_incast_stagger(room, 0, 1, std::slice::from_ref(&big_span), enabled),
                Duration::ZERO
            );
        }
        // Disabled for tiny transfers below threshold.
        assert_eq!(
            compute_pd_incast_stagger(0, 3, 8, std::slice::from_ref(&tiny_span), enabled),
            Duration::ZERO
        );
        // Enabled on 8-sender fan-in; slot rotates by room and slot 0 has zero wait.
        assert_eq!(
            compute_pd_incast_stagger(0, 0, 8, std::slice::from_ref(&big_span), enabled),
            Duration::ZERO
        );
        assert_eq!(
            compute_pd_incast_stagger(0, 3, 8, std::slice::from_ref(&big_span), enabled),
            Duration::from_micros(3 * DEFAULT_INCAST_MIN_STAGGER_US)
        );
        assert_eq!(
            compute_pd_incast_stagger(5, 3, 8, std::slice::from_ref(&big_span), enabled),
            Duration::ZERO
        );
        // Custom pace / min_stagger_us respected.
        let custom = IncastConfig {
            pace_gbytes_per_sec: 20.0,
            min_stagger_us: 1_000,
        };
        assert_eq!(
            compute_pd_incast_stagger(0, 2, 8, std::slice::from_ref(&big_span), custom),
            Duration::from_micros(2_000)
        );
        // Copy::Pages bandwidth-dominated path (`bw_us > min_stagger_us`):
        // 60_000_000 bytes at 6.0 GB/s = 10_000 us per slot -> slot 3 = 30_000 us.
        let bw_pages = Copy::Pages(ts_mooncake::PageGrid {
            src_pages: vec![0; 60],
            dst_pages: vec![0; 60],
            fields: vec![[0, 0, 0, 0, 1_000_000]],
        });
        assert_eq!(
            compute_pd_incast_stagger(0, 3, 8, std::slice::from_ref(&bw_pages), enabled),
            Duration::from_micros(30_000)
        );
        // Per-slot cap (`MAX_INCAST_PER_RANK_US = 50_000` us):
        // 600_000_000 bytes at 6.0 GB/s = 100_000 us -> clamped to 50_000 us per slot -> slot 2 = 100_000 us.
        let huge_pages = Copy::Pages(ts_mooncake::PageGrid {
            src_pages: vec![0; 600],
            dst_pages: vec![0; 600],
            fields: vec![[0, 0, 0, 0, 1_000_000]],
        });
        assert_eq!(
            compute_pd_incast_stagger(0, 2, 8, std::slice::from_ref(&huge_pages), enabled),
            Duration::from_micros(2 * MAX_INCAST_PER_RANK_US)
        );
        // `room = u64::MAX` with non-power-of-two `sender_count = 7` remains strictly collision-free.
        let mut staggers: Vec<Duration> = (0..7)
            .map(|idx| {
                compute_pd_incast_stagger(
                    u64::MAX,
                    idx,
                    7,
                    std::slice::from_ref(&big_span),
                    enabled,
                )
            })
            .collect();
        staggers.sort();
        let expected: Vec<Duration> = (0..7u64)
            .map(|slot| Duration::from_micros(slot * DEFAULT_INCAST_MIN_STAGGER_US))
            .collect();
        assert_eq!(staggers, expected);
    }

    #[test]
    fn planner_sender_set_skips_replicated_sole_sender_and_separates_pp_and_non_divisible_tp() {
        let make_reg = |contract: Contract, tp_size: i64, tp_rank: i64| RegistrationInfo {
            endpoint: "127.0.0.1".to_owned(),
            port: 9000,
            cache_id: "cache-0".to_owned(),
            session_id: "127.0.0.1:10000".to_owned(),
            tp_size,
            tp_rank,
            arena_base: 0x2000,
            layout: contract,
        };
        let make_prefill = |contract: &Contract,
                            tp_size: i64,
                            tp_rank: i64,
                            pp_rank: i64,
                            stages: Vec<Vec<String>>| {
            PrefillLayout {
                local: contract.clone(),
                wire: contract.clone(),
                arena_base: 0x1000,
                tp_size,
                tp_rank,
                pp_rank,
                fields_by_stage: stages,
            }
        };

        // 1) Replicated KV (shard_count == 1) on TP8 -> TP1, PP1:
        //    Only rank 0 sends; it must have sender_count == 1 (zero stagger).
        let replicated =
            Contract::from_wire(crate::layout::contract::tests::wire().as_bytes()).unwrap();
        let all_fields = vec![vec!["layer.0.kv".to_owned(), "layer.1.state".to_owned()]];
        let sole = plan_registration(
            &make_prefill(&replicated, 8, 0, 0, all_fields.clone()),
            &make_reg(replicated.clone(), 1, 0),
        )
        .unwrap();
        assert!(!sole.is_dummy);
        assert_eq!((sole.sender_index, sole.sender_count), (0, 1));
        let dummy = plan_registration(
            &make_prefill(&replicated, 8, 1, 0, all_fields.clone()),
            &make_reg(replicated.clone(), 1, 0),
        )
        .unwrap();
        assert!(dummy.is_dummy);
        assert_eq!((dummy.sender_index, dummy.sender_count), (0, 0));

        // 2) Sharded KVP8 (shard_count == 8) on TP8 -> TP1, PP1:
        //    All 8 ranks send concurrently with distinct indices 0..8.
        let mut sharded_json: serde_json::Value =
            serde_json::from_str(&crate::layout::contract::tests::wire()).unwrap();
        sharded_json["group_specs"][0]["shard_count"] = serde_json::json!(8);
        let sharded_prefill = Contract::from_wire(sharded_json.to_string().as_bytes()).unwrap();
        for rank in 0..8i64 {
            let planned = plan_registration(
                &make_prefill(&sharded_prefill, 8, rank, 0, all_fields.clone()),
                &make_reg(replicated.clone(), 1, 0),
            )
            .unwrap();
            assert_eq!(
                (planned.sender_index, planned.sender_count),
                (rank as usize, 8)
            );
        }

        // 3) Pipeline-parallel PP2 x TP4 (KVP4) -> TP1:
        //    Stage 0 ranks 0..4 and Stage 1 ranks 0..4 get 8 distinct indices 0..8.
        let mut pp_json: serde_json::Value =
            serde_json::from_str(&crate::layout::contract::tests::wire()).unwrap();
        pp_json["group_specs"][0]["shard_count"] = serde_json::json!(4);
        let pp_prefill = Contract::from_wire(pp_json.to_string().as_bytes()).unwrap();
        let pp_stages = vec![
            vec!["layer.0.kv".to_owned()],
            vec!["layer.1.state".to_owned()],
        ];
        // Stage 0 has sharded layer.0.kv (4 senders: tp 0..4); Stage 1 has replicated layer.1.state (1 sender: tp 0).
        // Total concurrent senders for decode rank 0 = 5 with distinct indices 0..5.
        let mut seen_indices = Vec::new();
        for tp in 0..4i64 {
            let p = plan_registration(
                &make_prefill(&pp_prefill, 4, tp, 0, pp_stages.clone()),
                &make_reg(replicated.clone(), 1, 0),
            )
            .unwrap();
            assert_eq!(p.sender_count, 5);
            seen_indices.push(p.sender_index);
        }
        let s1 = plan_registration(
            &make_prefill(&pp_prefill, 4, 0, 1, pp_stages.clone()),
            &make_reg(replicated.clone(), 1, 0),
        )
        .unwrap();
        assert_eq!(s1.sender_count, 5);
        seen_indices.push(s1.sender_index);
        assert_eq!(seen_indices, vec![0, 1, 2, 3, 4]);

        // 4) Non-divisible TP (head-partitioned TP8 -> TP3, global_extent = 24):
        //    Prefill rank local shape = [3], Decode rank local shape = [8].
        //    Decode rank 0 ([0..8)) intersects Prefill ranks {0, 1, 2} (3 senders, distinct indices 0..3).
        //    Decode rank 1 ([8..16)) intersects Prefill ranks {2, 3, 4, 5} (4 senders, distinct indices 0..4).
        let make_head_contract = |local_heads: i64| {
            let bytes = local_heads * 2;
            Contract::from_wire(
                serde_json::json!({
                    "plan": {
                        "prefix_granularity": 2,
                        "lcm_block_bytes": bytes,
                        "num_lcm_blocks": 15,
                        "groups": [
                            {"group_id": "history", "cache_blocks_per_lcm_block": 1, "page_count": 16}
                        ],
                        "planes": [
                            {"plane_id": "p0", "bytes_per_lcm_block": bytes, "arena_offset_bytes": 0}
                        ],
                        "fields": [
                            {"group_id": "history", "field_id": "layer.0.kv", "plane_id": "p0",
                             "shape": [local_heads], "dtype": "bfloat16", "field_offset_bytes": 0,
                             "page_stride_bytes": bytes}
                        ],
                        "resident_block_bytes": null
                    },
                    "group_specs": [
                        {"group_id": "history", "attn_kind": "full_history", "rows_per_page": 2,
                         "entry_stride_tokens": 1, "sliding_window_tokens": null, "replayable": false,
                         "transfer_policy": "full_suffix", "shard_count": 1}
                    ],
                    "transfer_schema": {
                        "fields": [
                            {"field_id": "layer.0.kv", "partition": {"axis": 0, "global_extent": 24, "global_parts": []}}
                        ]
                    },
                    "field_addresses": null
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap()
        };
        let p_head = make_head_contract(3);
        let d_head = make_head_contract(8);
        let one_stage = vec![vec!["layer.0.kv".to_owned()]];
        let enabled = IncastConfig {
            pace_gbytes_per_sec: 6.0,
            min_stagger_us: DEFAULT_INCAST_MIN_STAGGER_US,
        };
        let big_span = Copy::Spans {
            sources: vec![0; 512],
            destinations: vec![0; 512],
            lengths: vec![256; 512],
        };
        // Verify both sender indices AND actual per-destination staggers at room=0 are collision-free
        // (including rank 2 which serves both Decode rank 0 and Decode rank 1).
        let mut d0_staggers = Vec::new();
        for (idx, rank) in [0i64, 1, 2].into_iter().enumerate() {
            let p = plan_registration(
                &make_prefill(&p_head, 8, rank, 0, one_stage.clone()),
                &make_reg(d_head.clone(), 3, 0),
            )
            .unwrap();
            assert_eq!((p.sender_index, p.sender_count), (idx, 3));
            d0_staggers.push(compute_pd_incast_stagger(
                0,
                p.sender_index,
                p.sender_count,
                std::slice::from_ref(&big_span),
                enabled,
            ));
        }
        assert_eq!(
            d0_staggers,
            vec![
                Duration::ZERO,
                Duration::from_micros(DEFAULT_INCAST_MIN_STAGGER_US),
                Duration::from_micros(2 * DEFAULT_INCAST_MIN_STAGGER_US),
            ]
        );
        let mut d1_staggers = Vec::new();
        for (idx, rank) in [2i64, 3, 4, 5].into_iter().enumerate() {
            let p = plan_registration(
                &make_prefill(&p_head, 8, rank, 0, one_stage.clone()),
                &make_reg(d_head.clone(), 3, 1),
            )
            .unwrap();
            assert_eq!((p.sender_index, p.sender_count), (idx, 4));
            d1_staggers.push(compute_pd_incast_stagger(
                0,
                p.sender_index,
                p.sender_count,
                std::slice::from_ref(&big_span),
                enabled,
            ));
        }
        assert_eq!(
            d1_staggers,
            vec![
                Duration::ZERO,
                Duration::from_micros(DEFAULT_INCAST_MIN_STAGGER_US),
                Duration::from_micros(2 * DEFAULT_INCAST_MIN_STAGGER_US),
                Duration::from_micros(3 * DEFAULT_INCAST_MIN_STAGGER_US),
            ]
        );
    }

    #[test]
    fn incast_config_rejects_malformed_and_out_of_range_values() {
        let default = IncastConfig::parse_values(None, None).unwrap();
        assert_eq!(default.pace_gbytes_per_sec, 0.0);
        assert_eq!(default.min_stagger_us, DEFAULT_INCAST_MIN_STAGGER_US);

        let disabled = IncastConfig::parse_values(Some("0"), Some("0")).unwrap();
        assert_eq!(disabled.pace_gbytes_per_sec, 0.0);
        assert_eq!(disabled.min_stagger_us, 0);

        let custom = IncastConfig::parse_values(Some("8.5"), Some("3000")).unwrap();
        assert_eq!(custom.pace_gbytes_per_sec, 8.5);
        assert_eq!(custom.min_stagger_us, 3_000);

        assert!(IncastConfig::parse_values(Some("6,0"), None).is_err());
        assert!(IncastConfig::parse_values(Some(""), None).is_err());
        assert!(IncastConfig::parse_values(Some("-1.0"), None).is_err());
        assert!(IncastConfig::parse_values(Some("NaN"), None).is_err());
        assert!(IncastConfig::parse_values(Some("inf"), None).is_err());
        assert!(IncastConfig::parse_values(None, Some("abc")).is_err());
        assert!(IncastConfig::parse_values(None, Some("50001")).is_err());
    }

    #[test]
    fn transfer_queue_does_not_head_of_line_block_ready_work() {
        let queue = Arc::new(TransferQueue::new());
        let now = Instant::now();
        // Room 1 is deferred for 300ms; Room 2 arrives ready immediately.
        queue.delay(now + Duration::from_millis(300), 1u64);
        queue.push(2u64).unwrap();

        let started = Instant::now();
        assert_eq!(queue.recv(), Some(2));
        assert!(
            started.elapsed() < Duration::from_millis(200),
            "ready item must not wait behind a delayed item"
        );

        queue.close();
        assert_eq!(queue.recv(), Some(1));
        assert!(
            started.elapsed() >= Duration::from_millis(250),
            "delayed item should still wait until its deadline"
        );
        assert_eq!(queue.recv(), None);
    }

    #[test]
    fn transfer_queue_orders_delayed_by_deadline_prioritizes_due_and_cancels_promptly() {
        #[derive(Debug)]
        struct DropFlag {
            room: u64,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let queue = Arc::new(TransferQueue::new());
        let now = Instant::now();
        let cancelled_flag = Arc::new(AtomicBool::new(false));
        let due_flag = Arc::new(AtomicBool::new(false));
        let later_flag = Arc::new(AtomicBool::new(false));
        let ready_flag = Arc::new(AtomicBool::new(false));

        // Room 10 is already due; Room 20 is due in 250ms; Room 30 is due in 5s (cancelled);
        // Room 40 is freshly ready.
        queue.delay(
            now.checked_sub(Duration::from_millis(5)).unwrap_or(now),
            DropFlag {
                room: 10,
                dropped: due_flag.clone(),
            },
        );
        queue.delay(
            now + Duration::from_millis(250),
            DropFlag {
                room: 20,
                dropped: later_flag.clone(),
            },
        );
        queue.delay(
            now + Duration::from_secs(5),
            DropFlag {
                room: 30,
                dropped: cancelled_flag.clone(),
            },
        );
        queue
            .push(DropFlag {
                room: 40,
                dropped: ready_flag.clone(),
            })
            .unwrap();

        // Cancelling Room 30 drops its retirement handle immediately without waiting 5s.
        queue.cancel_where(|item| item.room == 30);
        assert!(cancelled_flag.load(Ordering::SeqCst));

        // Due delayed item (Room 10) takes priority over freshly queued ready item (Room 40).
        let first = queue.recv().unwrap();
        assert_eq!(first.room, 10);
        drop(first);
        assert!(due_flag.load(Ordering::SeqCst));

        // Ready Room 40 runs immediately without waiting for Room 20's 250ms deadline.
        let second = queue.recv().unwrap();
        assert_eq!(second.room, 40);
        drop(second);
        assert!(ready_flag.load(Ordering::SeqCst));

        // Room 20 runs once its 250ms deadline arrives, then closed queue exits cleanly.
        queue.close();
        let third = queue.recv().unwrap();
        assert_eq!(third.room, 20);
        drop(third);
        assert!(later_flag.load(Ordering::SeqCst));
        assert!(queue.recv().is_none());
        assert!(queue
            .push(DropFlag {
                room: 50,
                dropped: Arc::new(AtomicBool::new(false)),
            })
            .is_err());
    }

    #[test]
    fn transfer_queue_marks_stopped_on_worker_panic_and_rejects_pushes() {
        #[derive(Debug)]
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let queue = Arc::new(TransferQueue::new());
        let ready_dropped = Arc::new(AtomicBool::new(false));
        let delayed_dropped = Arc::new(AtomicBool::new(false));
        queue.push(DropFlag(ready_dropped.clone())).unwrap();
        queue.delay(
            Instant::now() + Duration::from_secs(5),
            DropFlag(delayed_dropped.clone()),
        );

        let worker_queue = queue.clone();
        let handle = thread::spawn(move || {
            let _exit = WorkerExitGuard(&worker_queue);
            panic!("simulated transfer worker panic");
        });
        assert!(handle.join().is_err());

        // Unwind guard drains queued items and makes future pushes fail fast like `mpsc`.
        assert!(ready_dropped.load(Ordering::SeqCst));
        assert!(delayed_dropped.load(Ordering::SeqCst));
        assert!(queue
            .push(DropFlag(Arc::new(AtomicBool::new(false))))
            .is_err());
    }
}

#[cfg(test)]
#[path = "../tests/unit/registration.rs"]
mod registration_tests;
