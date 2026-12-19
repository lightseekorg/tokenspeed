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

//! A Decode rank's peer: it finds a request's Prefill ranks through the
//! bootstrap server, registers with them once per route (and waits until
//! each acknowledged the registration), sends each admitted request's page
//! manifest, and collects their completions.
//!
//! Threads: one per bootstrap address connects its requests to their routes
//! (HTTP lookups), one handles the status socket, one watches the Prefill
//! nodes' health. The scheduling loop only registers requests and polls;
//! the forward thread hands over each plan's remote prefill
//! ([`DecodeOutbox`]). Routes and manifests are planned here, over the
//! rank's cache transfer contract ([`crate::layout`]).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex, MutexGuard,
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use ts_collective::{Group, Mesh, Reduce};

use crate::{
    batch::{BatchRows, Staged},
    control::{
        stalled_drains, BootstrapInfo, Draining, PdError, PdEvent, RemotePrefill, TransferPeer,
    },
    http,
    layout::{
        contract::Contract,
        manifest::{build_manifest, validate_manifest},
        registration::{plan_route, PrefillRoute},
        LayoutError,
    },
    sleep_or_stop,
    status::{RoomTable, TransferPoll},
    wire::{self, StatusMessage},
    PeerConfig, StartError, Transport,
};

/// How often an idle socket thread checks for shutdown.
const SOCKET_POLL: Duration = Duration::from_millis(100);

/// How long a bootstrap-server lookup may take.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

/// The most announcements a heartbeat repeats to one Prefill endpoint: a
/// beat must not fill the endpoint's queue, which registrations and
/// manifests share.
const ANNOUNCE_BURST: usize = 256;
/// How long a route's registration waits for every target's acknowledgment.
/// A control connection that fails discards its queue after five seconds
/// (`net`); this leaves room for a resend on a fresh connection.
const REGISTRATION_TIMEOUT: Duration = Duration::from_secs(10);

/// How often a registration not yet acknowledged by every target is resent.
const REGISTRATION_RESEND: Duration = Duration::from_secs(1);

/// A restarted Prefill can pass health checks but never acknowledge old rooms.
const MAX_RETIREMENT_RETRIES: u32 = 60;

/// A Decode rank's settings.
#[derive(Debug, Clone)]
pub struct DecodeConfig {
    /// What both roles share.
    pub peer: PeerConfig,
    /// What this rank registers with a Prefill rank: its cache arena base,
    /// its cache transfer contract's wire bytes (with its landing
    /// addresses), and its attention TP size and rank.
    pub arena_base: u64,
    /// See `arena_base`.
    pub layout: Vec<u8>,
    /// See `arena_base`.
    pub tp_size: i64,
    /// See `arena_base`.
    pub tp_rank: i64,
    /// Maximum wait for admission, then from manifest publication to KV arrival.
    pub waiting_timeout: Duration,
    /// How long to wait for CancelAck after the first attempt to send Cancel.
    /// Defaults to 60 seconds when omitted.
    pub retirement_timeout: Option<Duration>,
    /// How often the Prefill nodes' health is checked.
    pub heartbeat_interval: Duration,
    /// Failed checks in a row after which a Prefill node counts as lost.
    pub heartbeat_max_failures: u32,
}

/// A route registration waiting for its targets' replies.
#[derive(Default)]
struct Registering {
    acknowledged: BTreeSet<i64>,
    /// Why each rank that rejected the registration did; only the route's
    /// targets count.
    rejections: BTreeMap<i64, String>,
}

/// A Prefill rank a route reaches.
#[derive(Debug, Clone)]
struct Target {
    rank: i64,
    host: String,
    port: u16,
    is_dummy: bool,
}

/// The first available token and auxiliary fields reported for a room.
#[derive(Debug, Clone, Default)]
struct Landed {
    bootstrap_token: Option<i32>,
    spec_candidate_ids: Option<Vec<i32>>,
    draft_bootstrap: Option<bytes::Bytes>,
    bootstrap_logprob: Option<f64>,
    bootstrap_topk_row: Option<Vec<u8>>,
}

/// What a route's registered targets are kept by: the bootstrap address,
/// the room's Prefill DP group and the target ranks.
type ConnectionKey = (String, u64, Vec<i64>);

#[derive(Default)]
struct Cancellation {
    /// The cache the room's route registered, which its manifest names
    /// (else the current one); the cancellation and its acknowledgments name
    /// it too.
    cache_id: String,
    acknowledged: BTreeSet<i64>,
    first_send_at: Option<Instant>,
    last_send_at: Option<Instant>,
}

/// Cancellation delivery can outlive the request and its landing pages.
struct Retiring {
    cancellation: Cancellation,
    targets: Arc<Vec<Target>>,
    addr: String,
    retries_left: u32,
}

#[derive(Default)]
struct State {
    /// Changes whenever the cache is restored, even if its address is reused.
    cache_id: String,
    rooms: RoomTable,
    /// Only rooms approved by the replica can accept reports, connections
    /// or admissions. Late messages cannot bring a forgotten room back.
    tracked: HashSet<u64>,
    /// All registered requests, including those awaiting their first poll.
    rooms_by_rid: HashMap<String, u64>,
    expected: HashMap<u64, BTreeSet<i64>>,
    responses: HashMap<u64, BTreeSet<i64>>,
    pending: HashMap<u64, Landed>,
    landed: HashMap<u64, Landed>,
    cached_tokens: HashMap<u64, i64>,
    targets: HashMap<u64, Arc<Vec<Target>>>,
    admissions: HashMap<u64, i32>,
    /// The cache identity each attached room's route registered: its
    /// manifest names that cache, and so the transfer engine of that time.
    attached_caches: HashMap<u64, String>,
    waiting_since: HashMap<u64, Instant>,
    /// When this rank last published a room's manifest: its admission queue
    /// moved. A room waiting for admission waits on while it does.
    admitted_at: Option<Instant>,
    /// When one of the room's Prefill ranks last reported that it still
    /// works toward the room's KV (`wire::prefill_progress_frames`): the
    /// waits for the Prefill node restart there.
    prefill_progress_at: HashMap<u64, Instant>,
    cancellations: HashMap<u64, Cancellation>,
    retiring: HashMap<u64, Retiring>,
    /// Bootstrap address -> the rooms reading from it.
    addr_rooms: HashMap<String, HashSet<u64>>,
    /// Bootstrap address -> its route; the addresses the heartbeat watches.
    routes: HashMap<String, (Option<String>, Arc<PrefillRoute>)>,
    /// The routes every target acknowledged this cache's registration on.
    connections: HashMap<ConnectionKey, Arc<Vec<Target>>>,
    /// The connected rooms whose Prefill node defers the decode allocation: the
    /// node was told of each, and its notice admits the room here.
    announced: HashSet<u64>,
    /// The Prefill ranks whose notice arrived: the room's request holds
    /// every page of its prompt there.
    notices: HashMap<u64, BTreeSet<i64>>,
    /// Route registrations in progress, by id.
    registering: HashMap<u64, Registering>,
}

impl State {
    /// Fail a tracked room; an untracked one has nothing to fail.
    fn fail(&mut self, room: u64, reason: impl Into<String>) {
        if !self.tracked.contains(&room) {
            return;
        }
        self.rooms.record_failure(room, reason);
        self.rooms.update(room, TransferPoll::Failed);
    }

    fn awaiting_connection(&self, room: u64) -> bool {
        self.tracked.contains(&room)
            && self.rooms.get(room) == Some(TransferPoll::Bootstrapping)
            && !self.cancellations.contains_key(&room)
    }

    /// An announced room whose Prefill ranks have not all sent their notice.
    fn awaiting_notice(&self, room: u64) -> bool {
        self.announced.contains(&room)
            && !self.expected.get(&room).is_some_and(|expected| {
                self.notices
                    .get(&room)
                    .is_some_and(|notices| expected.is_subset(notices))
            })
    }

    /// Prefill rank `rank` still works toward `rooms`' KV: restart the waits
    /// for it. Only a room's own Prefill ranks count, and only for a room
    /// the loop still tracks.
    fn note_prefill_progress(&mut self, rank: i64, rooms: &[u64], now: Instant) {
        for &room in rooms {
            if self.tracked.contains(&room)
                && !self.cancellations.contains_key(&room)
                && self
                    .expected
                    .get(&room)
                    .is_some_and(|expected| expected.contains(&rank))
            {
                self.prefill_progress_at.insert(room, now);
            }
        }
    }

    /// When a wait for the Prefill node on `room` that began at `since`
    /// last restarted: at the room's latest progress report, if later.
    fn prefill_wait_start(&self, room: u64, since: Instant) -> Instant {
        self.prefill_progress_at
            .get(&room)
            .map_or(since, |&at| at.max(since))
    }

    /// Apply one Prefill rank's report.
    fn apply(&mut self, message: StatusMessage) {
        let room = message.room;
        if !self.tracked.contains(&room) || self.cancellations.contains_key(&room) {
            tracing::debug!(room, prefill_rank = message.prefill_rank, status = ?message.status, "ignoring late transfer status");
            return;
        }
        match message.status {
            TransferPoll::Success => {
                if self.rooms.get(room) == Some(TransferPoll::Failed) {
                    return;
                }
                let Some(expected) = self.expected.get(&room) else {
                    self.fail(
                        room,
                        "Received KV completion before its transfer route was registered",
                    );
                    return;
                };
                if !expected.contains(&message.prefill_rank) {
                    self.fail(
                        room,
                        "Received KV completion from an unexpected Prefill TP rank",
                    );
                    return;
                }
                // Keep the rank set through landing. A replay must not amend
                // partial metadata or rebuild a result waiting for poll().
                let arrived = self.responses.entry(room).or_default();
                if !arrived.insert(message.prefill_rank) {
                    return;
                }
                // TP ranks describe overlapping prefixes, not disjoint ranges.
                let cached = self.cached_tokens.entry(room).or_insert(0);
                *cached = (*cached).max(message.cached_tokens);
                // The rank carrying the first token need not complete last;
                // -1 is a rank without one.
                let token = match message.bootstrap_token {
                    -1 => None,
                    token => {
                        match i32::try_from(token).ok().filter(|token| *token >= 0) {
                            Some(token) => Some(token),
                            None => {
                                self.fail(
                                room,
                                format!("Received KV completion with an invalid first token {token}"),
                            );
                                return;
                            }
                        }
                    }
                };
                let pending = self.pending.entry(room).or_default();
                if let Some(token) = token {
                    pending.bootstrap_token.get_or_insert(token);
                }
                if let Some(ids) = message.spec_candidate_ids {
                    if pending.spec_candidate_ids.is_none()
                        || (pending.draft_bootstrap.is_none() && message.draft_bootstrap.is_some())
                    {
                        pending.spec_candidate_ids = Some(ids);
                        pending.draft_bootstrap = message.draft_bootstrap;
                    }
                }
                if let Some(logprob) = message.bootstrap_logprob {
                    pending.bootstrap_logprob.get_or_insert(logprob);
                }
                if let Some(row) = message.bootstrap_topk_row {
                    pending.bootstrap_topk_row.get_or_insert(row);
                }
                if arrived.len() < expected.len() {
                    return;
                }
                if arrived != expected {
                    self.fail(
                        room,
                        "Prefill TP completion set disagrees with the transfer route",
                    );
                    return;
                }
                let landed = self.pending.remove(&room).unwrap_or_default();
                if landed.bootstrap_token.is_none() {
                    // The first decode feeds on that token: without it the
                    // request cannot run here.
                    self.fail(
                        room,
                        "Every Prefill rank reported the KV landed without the request's first token",
                    );
                    return;
                }
                self.landed.insert(room, landed);
                self.rooms.update(room, TransferPoll::Success);
            }
            TransferPoll::Failed => {
                self.fail(
                    room,
                    "Failed to get kvcache from prefill instance, it might be dead",
                );
            }
            // A Prefill rank's notice. It is not a state of this room: the
            // room is bootstrapped once this rank connected it.
            TransferPoll::Bootstrapped => {
                self.notices
                    .entry(room)
                    .or_default()
                    .insert(message.prefill_rank);
            }
            status => self.rooms.update(room, status),
        }
    }

    /// A room is connected to `targets`, the ranks `route` names at `addr`:
    /// it is bootstrapped. A room whose request ended while the lookups ran
    /// stays forgotten. Returns whether the room was still tracked.
    fn attach(
        &mut self,
        room: u64,
        addr: &str,
        route: &PrefillRoute,
        targets: Arc<Vec<Target>>,
    ) -> bool {
        if !self.awaiting_connection(room) {
            return false;
        }
        self.expected
            .insert(room, route.expected_prefill_ranks.iter().copied().collect());
        self.targets.insert(room, targets);
        self.attached_caches.insert(room, self.cache_id.clone());
        self.addr_rooms
            .entry(addr.to_owned())
            .or_default()
            .insert(room);
        if route.deferred {
            self.announced.insert(room);
        }
        self.rooms.update(room, TransferPoll::Bootstrapped);
        true
    }

    fn acknowledge_cancellation(&mut self, room: u64, cache_id: &str, rank: i64) {
        if let Some(retiring) = self.retiring.get_mut(&room) {
            if retiring.cancellation.cache_id == cache_id
                && retiring.targets.iter().any(|target| target.rank == rank)
            {
                retiring.cancellation.acknowledged.insert(rank);
                if retiring
                    .targets
                    .iter()
                    .all(|target| retiring.cancellation.acknowledged.contains(&target.rank))
                {
                    self.retiring.remove(&room);
                }
            }
            return;
        }
        if !self
            .targets
            .get(&room)
            .is_some_and(|targets| targets.iter().any(|target| target.rank == rank))
        {
            return;
        }
        if let Some(cancellation) = self
            .cancellations
            .get_mut(&room)
            .filter(|cancellation| cancellation.cache_id == cache_id)
        {
            cancellation.acknowledged.insert(rank);
        }
    }

    fn cancellation_retired(&self, room: u64) -> bool {
        let Some(cancellation) = self.cancellations.get(&room) else {
            return false;
        };
        // No manifest ever named these pages. The state lock excludes a
        // concurrent admission, which also checks the cancellation marker.
        !self.admissions.contains_key(&room)
            || self.targets.get(&room).is_some_and(|targets| {
                targets
                    .iter()
                    .all(|target| cancellation.acknowledged.contains(&target.rank))
            })
    }

    /// The Prefill node at bootstrap address `addr` is lost: forget its
    /// route and its connections, and fail its unfinished rooms. Returns how
    /// many failed.
    fn lose_node(&mut self, addr: &str) -> usize {
        self.connections
            .retain(|(connected, _, _), _| connected != addr);
        self.routes.remove(addr);
        self.retiring.retain(|_, retiring| retiring.addr != addr);
        let rooms = self.addr_rooms.remove(addr).unwrap_or_default();
        let mut affected = 0;
        for room in rooms {
            if matches!(
                self.rooms.get(room),
                None | Some(TransferPoll::Success | TransferPoll::Failed)
            ) || self.rooms.has_failure(room)
            {
                continue;
            }
            self.fail(
                room,
                format!("Losing connection with prefill instance (bootstrap_addr: {addr})"),
            );
            affected += 1;
        }
        affected
    }

    fn clear(&mut self, room: u64, addr: &str) {
        if let (Some(cancellation), Some(targets)) =
            (self.cancellations.remove(&room), self.targets.remove(&room))
        {
            if cancellation.cache_id == self.cache_id
                && self.routes.contains_key(addr)
                && targets
                    .iter()
                    .any(|target| !cancellation.acknowledged.contains(&target.rank))
            {
                self.retiring.insert(
                    room,
                    Retiring {
                        cancellation,
                        targets,
                        addr: addr.to_owned(),
                        retries_left: MAX_RETIREMENT_RETRIES,
                    },
                );
            }
        }
        self.rooms.remove(room);
        self.tracked.remove(&room);
        self.expected.remove(&room);
        self.responses.remove(&room);
        self.pending.remove(&room);
        self.landed.remove(&room);
        self.cached_tokens.remove(&room);
        self.targets.remove(&room);
        self.attached_caches.remove(&room);
        self.admissions.remove(&room);
        self.waiting_since.remove(&room);
        self.prefill_progress_at.remove(&room);
        self.announced.remove(&room);
        self.notices.remove(&room);
        if let Some(rooms) = self.addr_rooms.get_mut(addr) {
            rooms.remove(&room);
        }
    }
}

struct Shared {
    transport: Arc<Transport>,
    state: Mutex<State>,
    local_ip: String,
    engine_rank: i64,
    arena_base: u64,
    /// The contract's wire bytes, as registered.
    layout_wire: Vec<u8>,
    layout: Contract,
    tp_size: i64,
    tp_rank: i64,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    /// Signaled when a Prefill rank replies to a registration.
    registration_replied: Condvar,
    /// The id of the next route registration.
    next_registration_id: AtomicU64,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("the PD state lock is poisoned")
    }

    /// Prefill rank `rank` installed registration `id` of cache `cache_id`,
    /// or rejected it for `rejection`.
    fn reply_to_registration(&self, id: u64, cache_id: &str, rank: i64, rejection: Option<String>) {
        let mut state = self.state();
        if cache_id != state.cache_id {
            return;
        }
        let Some(registering) = state.registering.get_mut(&id) else {
            return;
        };
        match rejection {
            None => {
                registering.acknowledged.insert(rank);
            }
            Some(reason) => {
                registering.rejections.entry(rank).or_insert(reason);
            }
        }
        self.registration_replied.notify_all();
    }

    /// Register the current cache with a route's `targets`, resending until
    /// every target acknowledged it: a registration queued on a control
    /// socket is lost with that socket's backlog when its connection fails
    /// (`net::Sockets`). Returns the state lock once every target
    /// acknowledged, `None` if the room stopped waiting for its connection
    /// or the cache is being or was replaced meanwhile, and an error when a target
    /// rejected the registration or the targets did not all acknowledge it
    /// within [`REGISTRATION_TIMEOUT`].
    fn register<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        room: u64,
        targets: &[Target],
    ) -> Result<Option<MutexGuard<'a, State>>, String> {
        let id = self.next_registration_id.fetch_add(1, Ordering::Relaxed);
        let cache_id = state.cache_id.clone();
        // Built under the incarnation lock: the frames name the current
        // cache and session, both replaced together on a wake.
        let frames = wire::registration_frames(
            &self.local_ip,
            self.transport.sockets.port(),
            &self.transport.session_id(),
            &cache_id,
            self.arena_base,
            &self.layout_wire,
            self.tp_size,
            self.tp_rank,
            id,
        );
        state.registering.insert(id, Registering::default());
        let deadline = Instant::now() + REGISTRATION_TIMEOUT;
        let mut resend_at = Instant::now();
        let mut refused = None;
        let outcome = loop {
            if !state.awaiting_connection(room) || state.cache_id != cache_id {
                break Ok(false);
            }
            let registering = &state.registering[&id];
            if let Some((rank, reason)) = targets
                .iter()
                .find_map(|target| registering.rejections.get_key_value(&target.rank))
            {
                break Err(format!(
                    "Prefill rank {rank} rejected the Decode cache registration: {reason}"
                ));
            }
            let acknowledged = &registering.acknowledged;
            let unacknowledged: Vec<&Target> = targets
                .iter()
                .filter(|target| !acknowledged.contains(&target.rank))
                .collect();
            if unacknowledged.is_empty() {
                break Ok(true);
            }
            let now = Instant::now();
            if now >= deadline {
                let ranks: Vec<i64> = unacknowledged.iter().map(|target| target.rank).collect();
                let refused = refused
                    .map(|error| format!("; the last resend was refused: {error}"))
                    .unwrap_or_default();
                break Err(format!(
                    "Prefill ranks {ranks:?} did not acknowledge the Decode cache registration \
                     within {REGISTRATION_TIMEOUT:?} (Prefill must run a version that \
                     acknowledges registrations){refused}"
                ));
            }
            if now >= resend_at {
                // A room's pre-allocation follows on these same sockets. A
                // refused enqueue (a full or retiring queue) is retried on the
                // next resend, within the deadline.
                refused = None;
                for target in &unacknowledged {
                    if let Err(error) =
                        self.transport
                            .sockets
                            .send(&target.host, target.port, frames.clone())
                    {
                        refused = Some(error.to_string());
                    }
                }
                resend_at = now + REGISTRATION_RESEND;
            }
            state = self
                .registration_replied
                .wait_timeout(state, resend_at.min(deadline) - now)
                .expect("the PD state lock is poisoned")
                .0;
        };
        state.registering.remove(&id);
        match outcome {
            Ok(true) => Ok(Some(state)),
            Ok(false) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Record the replica decision before forgetting the room. Only the
    /// leader counts it, even when another rank was the one missing an ACK.
    fn record_timeout_release(
        &self,
        drain: &Draining,
        now: Instant,
        timeout: Duration,
        leader: bool,
    ) {
        let room = drain.room;
        let state = self.state();
        let cancellation = &state.cancellations[&room];
        let waited = cancellation
            .first_send_at
            .map(|start| now.saturating_duration_since(start));
        let missing_ranks: Vec<_> = state
            .targets
            .get(&room)
            .into_iter()
            .flat_map(|targets| targets.iter())
            .map(|target| target.rank)
            .filter(|rank| !cancellation.acknowledged.contains(rank))
            .collect();
        let cache_id = cancellation.cache_id.clone();
        drop(state);
        let protocol = self.transport.protocol.as_str();
        tracing::warn!(
            rid = %drain.rid,
            bootstrap_room = room,
            cache_id,
            rank = self.engine_rank,
            leader,
            protocol,
            timeout_secs = timeout.as_secs_f64(),
            waited_secs = waited.map(|elapsed| elapsed.as_secs_f64()),
            draining_secs = (now - drain.since).as_secs_f64(),
            ?missing_ranks,
            "event=ts_decode_kv_timeout_release releasing failed KV for reuse without a replica-wide write fence"
        );
        if leader {
            if let Some(metrics) = &self.metrics {
                metrics.record_decode_kv_timeout_release(protocol);
            }
        }
    }

    /// Queue cancellation on the same sockets as registration and manifests.
    /// Retrying an unacknowledged request is safe and does not block the loop.
    fn cancel(&self, room: u64) {
        let mut state = self.state();
        if !state.tracked.contains(&room) {
            return;
        }
        if !state.rooms.has_failure(room) {
            state.fail(
                room,
                "KV receive cancelled; waiting for remote writes to retire",
            );
        } else {
            state.rooms.update(room, TransferPoll::Failed);
        }
        let cache_id = state
            .attached_caches
            .get(&room)
            .unwrap_or(&state.cache_id)
            .clone();
        let targets = state.targets.get(&room).cloned();
        let cancellation = state
            .cancellations
            .entry(room)
            .or_insert_with(|| Cancellation {
                cache_id,
                ..Cancellation::default()
            });
        let Some(targets) = targets else { return };
        self.send_cancellation(room, cancellation, &targets);
    }

    fn retry_cancellations(&self) {
        self.state().retiring.retain(|&room, retiring| {
            if self.send_cancellation(room, &mut retiring.cancellation, &retiring.targets) {
                retiring.retries_left -= 1;
            }
            retiring.retries_left > 0
        });
    }

    /// Count one attempt per due round, even if the send queue is full.
    fn send_cancellation(
        &self,
        room: u64,
        cancellation: &mut Cancellation,
        targets: &[Target],
    ) -> bool {
        if cancellation
            .last_send_at
            .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
        {
            return false;
        }
        let now = Instant::now();
        cancellation.first_send_at.get_or_insert(now);
        cancellation.last_send_at = Some(now);
        let acknowledged = cancellation.acknowledged.len();
        let frames = wire::cancellation_frames(room, &cancellation.cache_id);
        for target in targets
            .iter()
            .filter(|target| !cancellation.acknowledged.contains(&target.rank))
        {
            // A full queue is retried on the next cancellation poll.
            let _ =
                self.transport
                    .sockets
                    .send_coalesced(&target.host, target.port, frames.clone());
        }
        let target_count = targets.len();
        tracing::debug!(
            room,
            acknowledged,
            targets = target_count,
            "attempted KV cancellation"
        );
        true
    }

    /// Revalidate before attaching a new room: a healthy address may be a new P.
    fn route(&self, addr: &str, expected: Option<&str>) -> Result<Arc<PrefillRoute>, String> {
        let info = http::get_text(
            &format!("http://{addr}/route?engine_rank=-1&target_dp_group=-1"),
            LOOKUP_TIMEOUT,
        )
        .map_err(|error| {
            tracing::error!(addr, error, "cannot fetch the prefill parallel info");
            format!("Could not fetch prefill parallel info from bootstrap_addr: {addr}")
        })?;
        let description: serde_json::Value = serde_json::from_str(&info)
            .map_err(|error| format!("invalid prefill route: {error}"))?;
        let version = description["route_version"].as_str().map(str::to_owned);
        if expected.is_some() && expected != version.as_deref() {
            return Err("P route changed after embedding admission".into());
        }
        {
            let state = self.state();
            if let Some((known_version, route)) = state.routes.get(addr) {
                if version.is_some() && *known_version == version {
                    return Ok(route.clone());
                }
            }
        }
        let route = Arc::new(
            plan_route(&info, &self.layout, self.tp_size, self.tp_rank).map_err(|error| error.0)?,
        );
        let mut state = self.state();
        // Existing rooms retain their targets and cancellation acknowledgments. Only new
        // rooms resolve the replacement ranks and register with them again.
        state
            .connections
            .retain(|(connected, _, _), _| connected != addr);
        state
            .routes
            .insert(addr.to_owned(), (version, route.clone()));
        Ok(route)
    }

    /// Connect a room to its Prefill ranks:
    /// look up the route, register with its ranks the first time the route
    /// is used (recording the route once every rank acknowledged), and mark
    /// the room bootstrapped.
    fn connect(&self, room: u64, addr: &str, expected: Option<&str>) -> Result<(), String> {
        let started = tracing::enabled!(tracing::Level::DEBUG).then(Instant::now);
        let cache_id = {
            let state = self.state();
            if !state.awaiting_connection(room) {
                return Ok(());
            }
            state.cache_id.clone()
        };
        let route = self.route(addr, expected)?;
        if let Some(started) = started {
            tracing::debug!(
                room,
                bootstrap_addr = addr,
                elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                "event=ts_decode_route_resolved"
            );
        }
        let dp_group = room % route.prefill_dp_size.max(1) as u64;
        let key: ConnectionKey = (addr.to_owned(), dp_group, route.target_tp_ranks.clone());
        let known = self.state().connections.get(&key).cloned();
        let targets = match known {
            Some(targets) => targets,
            None => {
                let mut targets = Vec::with_capacity(route.target_tp_ranks.len());
                // Bind each lookup to the same generation even if a P rank restarts
                // between the parallel-info read and the final target lookup.
                let version_query =
                    expected.map_or(String::new(), |v| format!("&route_version={v}"));
                for &rank in &route.target_tp_ranks {
                    // A retired worker only finishes the HTTP call already
                    // in progress; do not start another lookup for an ended room.
                    if !self.state().awaiting_connection(room) {
                        return Ok(());
                    }
                    let lookup_failed = || {
                        format!(
                            "Could not fetch bootstrap info for engine rank: {} and \
                             target_dp_group: {dp_group}",
                            self.engine_rank
                        )
                    };
                    let body = http::get_text(
                        &format!(
                            "http://{addr}/route?engine_rank={rank}&target_dp_group={dp_group}{version_query}"
                        ),
                        LOOKUP_TIMEOUT,
                    )
                    .map_err(|error| {
                        tracing::error!(addr, rank, error, "cannot fetch a prefill rank");
                        lookup_failed()
                    })?;
                    let info: serde_json::Value =
                        serde_json::from_str(&body).map_err(|_| lookup_failed())?;
                    let host = info["rank_ip"].as_str().ok_or_else(lookup_failed)?;
                    let port = info["rank_port"]
                        .as_u64()
                        .and_then(|port| u16::try_from(port).ok())
                        .ok_or_else(lookup_failed)?;
                    targets.push(Target {
                        rank,
                        host: host.to_owned(),
                        port,
                        is_dummy: route.dummy_tp_ranks.contains(&rank),
                    });
                }
                Arc::new(targets)
            }
        };
        let mut state = self.state();
        // The HTTP lookup may outlive a cancelled request or a cache release.
        // Do not repopulate the new cache's connections with that old work.
        if !state.awaiting_connection(room) {
            return Ok(());
        }
        if state.cache_id != cache_id {
            // The transfer engine is being or was replaced: connect again,
            // registering the new cache.
            drop(state);
            return self.connect(room, addr, expected);
        }
        if !state.connections.contains_key(&key) {
            state = match self.register(state, room, &targets)? {
                Some(state) => state,
                // The transfer engine is being or was replaced: a room still
                // waiting connects again, registering the new cache.
                None if self.state().awaiting_connection(room) => {
                    return self.connect(room, addr, expected)
                }
                None => return Ok(()),
            };
            state.connections.insert(key, targets.clone());
        }
        if state.attach(room, addr, &route, targets.clone()) {
            tracing::debug!(
                room,
                bootstrap_addr = addr,
                elapsed_ms = started.map(|at| at.elapsed().as_secs_f64() * 1000.0),
                "event=ts_decode_connected"
            );
            if route.deferred {
                // The heartbeat repeats it until every rank answered.
                for target in targets.iter() {
                    let _ = self.transport.sockets.send_coalesced(
                        &target.host,
                        target.port,
                        wire::announce_frames(room, &state.cache_id),
                    );
                }
            }
        }
        Ok(())
    }

    /// Fail every unfinished room reading from a lost Prefill node.
    fn lose_node(&self, addr: &str) {
        let affected = self.state().lose_node(addr);
        if let Some(metrics) = &self.metrics {
            for _ in 0..affected {
                metrics.record_failure();
            }
        }
        tracing::error!(
            addr,
            affected,
            "lost the connection with a prefill instance"
        );
    }

    /// An announcement or its answer may be lost: repeat the announcements
    /// of the rooms still waiting for a notice, in room order from `resume`,
    /// at most [`ANNOUNCE_BURST`] per endpoint and none to an endpoint whose
    /// queue is full. Returns the first room left out, where the next beat
    /// starts, or 0 when every room was covered.
    fn announce_waiting(&self, resume: u64) -> u64 {
        let state = self.state();
        let mut waiting: Vec<u64> = state
            .announced
            .iter()
            .copied()
            .filter(|&room| state.awaiting_notice(room) && !state.cancellations.contains_key(&room))
            .collect();
        waiting.sort_unstable();
        let start = waiting.partition_point(|&room| room < resume);
        waiting.rotate_left(start);
        let mut sent: HashMap<(&str, u16), usize> = HashMap::new();
        let mut left_out = None;
        for &room in &waiting {
            let Some(targets) = state.targets.get(&room) else {
                continue;
            };
            if targets.iter().any(|target| {
                sent.get(&(target.host.as_str(), target.port))
                    .is_some_and(|&count| count >= ANNOUNCE_BURST)
            }) {
                left_out.get_or_insert(room);
                continue;
            }
            // Announce the cache identity registered for this room.
            let cache_id = state.attached_caches.get(&room).unwrap_or(&state.cache_id);
            for target in targets.iter() {
                let count = sent.entry((target.host.as_str(), target.port)).or_default();
                match self.transport.sockets.send_coalesced(
                    &target.host,
                    target.port,
                    wire::announce_frames(room, cache_id),
                ) {
                    Ok(()) => *count += 1,
                    Err(_) => {
                        *count = ANNOUNCE_BURST;
                        left_out.get_or_insert(room);
                    }
                }
            }
        }
        left_out.unwrap_or(0)
    }

    fn watch(&self, interval: Duration, max_failures: u32, stop: &mpsc::Receiver<()>) {
        let mut failures: HashMap<String, u32> = HashMap::new();
        let mut resume = 0;
        while !sleep_or_stop(stop, interval) {
            let addrs: Vec<String> = {
                let state = self.state();
                failures.retain(|addr, _| state.routes.contains_key(addr));
                state.routes.keys().cloned().collect()
            };
            for addr in addrs {
                let count = failures.entry(addr.clone()).or_insert(0);
                if http::healthy(
                    &format!("http://{addr}/health"),
                    Duration::from_secs(2),
                    Duration::from_secs(3),
                ) {
                    *count = 0;
                    // Drop the rooms that ended.
                    let mut state = self.state();
                    let State {
                        rooms, addr_rooms, ..
                    } = &mut *state;
                    if let Some(tracked) = addr_rooms.get_mut(&addr) {
                        tracked.retain(|&room| rooms.get(room).is_some());
                    }
                } else {
                    tracing::info!(addr, "attempting to reconnect to a prefill instance");
                    *count += 1;
                }
                if *count >= max_failures {
                    self.lose_node(&addr);
                }
            }
            resume = self.announce_waiting(resume);
        }
    }
}

/// Where the forward thread hands a Decode rank's peer its work; never
/// waits for a transfer.
///
/// A plan's remote prefill is staged when the plan goes to the data plane
/// ([`DecodeOutbox::stage_remote_prefill`]) and handed over by the data plane
/// once the plan's page zeroing finished
/// ([`DecodeOutbox::hand_over_remote_prefill`]): the Prefill ranks' writes
/// are not ordered with the device's, so the pages they land in must be
/// sanitized first.
#[derive(Clone)]
pub struct DecodeOutbox {
    shared: Arc<Shared>,
    staged: Staged,
}

impl DecodeOutbox {
    /// A sleep releases the cache: deregister it from the transfer engine,
    /// refused while a tracked request's KV may still land.
    pub fn release_registration(&self) -> Result<(), String> {
        let state = self.shared.state();
        let mut receiving: Vec<u64> = state.rooms_by_rid.values().copied().collect();
        if !receiving.is_empty() {
            receiving.sort_unstable();
            return Err(format!(
                "cannot release the cache while KV receives are in flight: rooms {receiving:?}"
            ));
        }
        self.shared.transport.release_regions()
    }

    /// A wake re-mapped the cache: replace both its transfer engine and its
    /// identity. The next request registers this incarnation even when the
    /// engine reuses an earlier transport address.
    pub fn restore_registration(&self) -> Result<(), String> {
        let cache_id = crate::new_instance_id()
            .map_err(StartError::CacheIdentity)
            .map_err(|error| error.to_string())?;
        let mut state = self.shared.state();
        self.shared.transport.restore_regions(true)?;
        state.cache_id = cache_id;
        state.retiring.clear();
        state.connections.clear();
        Ok(())
    }

    /// Stage a plan's remote prefill: the prompts whose pages it admitted.
    pub fn stage_remote_prefill(&self, rows: BatchRows) -> Result<(), String> {
        self.staged.stage(rows)
    }

    /// Whether a staged remote prefill still waits to be handed over.
    pub fn remote_prefill_pending(&self) -> bool {
        self.staged.is_pending()
    }

    /// Take the staged remote prefill out of the plan for deferred handover.
    ///
    /// Returning the guard marks the staged batch as handed over on the plan
    /// immediately while letting the caller wait for device fences off the
    /// forward thread before sending manifests.
    ///
    /// # Errors
    ///
    /// Returns [`RemotePrefillHandoverError::Staging`] if taking the staged
    /// batch from the plan fails (for example when no remote prefill is
    /// currently staged), or [`RemotePrefillHandoverError::MixedBatch`] if the
    /// staged batch mixes extend and non-extend rows (`num_extends !=
    /// request_ids.len()`). In the mixed-batch case, every tracked room in the
    /// batch is failed before returning the error.
    pub fn take_staged_remote_prefill(
        &self,
    ) -> Result<PendingRemotePrefill, RemotePrefillHandoverError> {
        let rows = self
            .staged
            .take()
            .map_err(RemotePrefillHandoverError::Staging)?;
        if rows.num_extends != rows.request_ids.len() {
            let error = RemotePrefillHandoverError::MixedBatch;
            let reason = error.to_string();
            fail_rooms(&self.shared, &rows.request_ids, &reason);
            return Err(error);
        }
        Ok(PendingRemotePrefill {
            shared: Arc::clone(&self.shared),
            rows: Some(rows),
        })
    }

    /// The staged remote prefill's pages are sanitized: send each admitted
    /// prompt's manifest to its Prefill ranks (`HostDecodePeer.execute`).
    /// Every row is planned before any goes out.
    pub fn hand_over_remote_prefill(&self) -> Result<(), String> {
        self.take_staged_remote_prefill()
            .and_then(PendingRemotePrefill::hand_over)
            .map_err(|error| error.to_string())
    }

    #[cfg(test)]
    fn receive(&self, rid: &str, room: u64, request_pool_index: i32, manifest: &[u8]) {
        receive_manifest(&self.shared, rid, room, request_pool_index, manifest);
    }
}

/// Errors returned when taking or handing over a staged Decode remote prefill.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RemotePrefillHandoverError {
    /// Taking the staged batch from the plan failed (for example, when no
    /// remote prefill is currently staged).
    #[error("{0}")]
    Staging(String),
    /// The staged batch mixes extend and non-extend rows.
    #[error("CachePD Decode admission does not support mixed batches")]
    MixedBatch,
    /// Building, validating, or serializing a row's destination manifest failed.
    #[error(transparent)]
    Manifest(#[from] LayoutError),
}

/// A staged remote prefill taken from [`DecodeOutbox`] awaiting device fences.
///
/// Dropping this handle without calling [`PendingRemotePrefill::hand_over`]
/// fails every tracked room in the batch so requests never wait forever on an
/// abandoned transfer.
pub struct PendingRemotePrefill {
    shared: Arc<Shared>,
    rows: Option<BatchRows>,
}

impl PendingRemotePrefill {
    /// Plan every row's manifest and send them to their Prefill ranks.
    ///
    /// # Errors
    ///
    /// Returns [`RemotePrefillHandoverError::Manifest`] if building,
    /// validating, or serializing any row's destination manifest fails. On
    /// error, no manifests are sent and every tracked room in the batch is
    /// failed before returning the error.
    pub fn hand_over(mut self) -> Result<(), RemotePrefillHandoverError> {
        let Some(rows) = self.rows.as_ref() else {
            return Ok(());
        };
        let layout = &self.shared.layout;
        let mut pending = Vec::new();
        for (index, rid) in rows.request_ids.iter().enumerate() {
            let Some(room) = self.shared.state().rooms_by_rid.get(rid).copied() else {
                continue;
            };
            let manifest = match build_manifest(
                &rows.tables,
                layout,
                index,
                i64::from(rows.extend_prefix_lens[index]),
                i64::from(rows.prefill_lengths[index]),
                rows.state_prefix_cached[index],
            )
            .and_then(|manifest| {
                validate_manifest(&manifest, layout, "destination")?;
                manifest.to_wire()
            }) {
                Ok(manifest) => manifest,
                Err(error) => {
                    let error = RemotePrefillHandoverError::from(error);
                    let reason = error.to_string();
                    if let Some(rows) = self.rows.take() {
                        fail_rooms(&self.shared, &rows.request_ids, &reason);
                    }
                    return Err(error);
                }
            };
            tracing::debug!(
                rid,
                room,
                prefix_tokens = rows.extend_prefix_lens[index],
                prompt_tokens = rows.prefill_lengths[index],
                request_pool_index = rows.request_pool_indices[index],
                "decode landing manifest prepared"
            );
            pending.push((index, room, manifest));
        }
        for (index, room, manifest) in pending {
            receive_manifest(
                &self.shared,
                &rows.request_ids[index],
                room,
                rows.request_pool_indices[index],
                &manifest,
            );
        }
        self.rows = None;
        Ok(())
    }

    /// Fail every tracked room in the pending batch (for fence-wait failures).
    pub fn fail(mut self, reason: &str) {
        if let Some(rows) = self.rows.take() {
            fail_rooms(&self.shared, &rows.request_ids, reason);
        }
    }
}

impl fmt::Debug for PendingRemotePrefill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingRemotePrefill")
            .field("pending", &self.rows.is_some())
            .field(
                "num_requests",
                &self.rows.as_ref().map_or(0, |rows| rows.request_ids.len()),
            )
            .finish_non_exhaustive()
    }
}

impl Drop for PendingRemotePrefill {
    fn drop(&mut self) {
        if let Some(rows) = self.rows.take() {
            fail_rooms(
                &self.shared,
                &rows.request_ids,
                "remote prefill handover abandoned before device fences completed",
            );
        }
    }
}

fn fail_rooms(shared: &Shared, request_ids: &[String], reason: &str) {
    // Drop-safe: recover even from a poisoned lock instead of aborting during unwind.
    let mut state = shared
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for rid in request_ids {
        if let Some(room) = state.rooms_by_rid.get(rid).copied() {
            state.fail(room, reason);
        }
    }
}

/// A request's pages are admitted: send its manifest to its Prefill
/// ranks; its KV lands at `request_pool_index`.
fn receive_manifest(
    shared: &Shared,
    rid: &str,
    room: u64,
    request_pool_index: i32,
    manifest: &[u8],
) {
    let mut state = shared.state();
    if !state.tracked.contains(&room)
        || state.cancellations.contains_key(&room)
        || state.rooms.get(room) == Some(TransferPoll::Failed)
    {
        // The loop ended the request (its transfer failed) after it
        // planned this admission: its pages go back, so no Prefill
        // rank may write them.
        tracing::debug!(rid, room, "not pre-allocating an ended request");
        return;
    }
    let Some(targets) = state.targets.get(&room).cloned() else {
        state.fail(
            room,
            "cannot publish a cache manifest without a registered route",
        );
        return;
    };
    state.admissions.insert(room, request_pool_index);
    let now = Instant::now();
    state.admitted_at = Some(now);
    state.waiting_since.entry(room).or_insert(now);
    state.rooms.update(room, TransferPoll::WaitingForInput);
    for target in targets.iter() {
        if let Err(error) = shared.transport.sockets.send(
            &target.host,
            target.port,
            wire::preallocation_frames(
                room,
                &state.cache_id,
                (!target.is_dummy).then_some(manifest),
            ),
        ) {
            // Some targets may already have their manifest: keep the
            // admission and let cancellation retire it.
            state.fail(room, error.to_string());
            return;
        }
    }
    drop(state);
    tracing::debug!(
        rid,
        room,
        request_pool_index,
        targets = targets.len(),
        manifest_bytes = manifest.len(),
        "event=ts_decode_manifest_queued"
    );
}

/// The first poll uses the same replica MIN as transfer progress. These
/// votes never go on the wire. A conflict wins even over a concurrent abort.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BootstrapVote {
    RoomConflict = -3,
    Cancelled = -2,
    Connect = -1,
}

struct PendingConnection {
    vote: BootstrapVote,
    version: Option<String>,
}

/// One request's transfer as the scheduling loop tracks it.
struct Receiver {
    room: u64,
    pending: Option<PendingConnection>,
    addr: String,
    started: Instant,
    /// When every Prefill rank's notice had arrived for an announced room:
    /// the admission timeout restarts there.
    noticed: Option<Instant>,
    local: TransferPoll,
    concluded: Option<TransferPoll>,
    draining: Option<Draining>,
}

// Replica MIN delays retirement while any rank is waiting. Once all are
// ready, a timeout on any rank is counted once by the replica leader.
const WAIT: i64 = 0;
const ACK_TIMEOUT: i64 = 1;
const RETIRED: i64 = 2;
const DEFAULT_CANCEL_ACK_TIMEOUT: Duration = Duration::from_secs(60);

/// A Decode rank's PD transfer peer.
pub struct DecodePeer {
    shared: Arc<Shared>,
    connect: HashMap<String, mpsc::Sender<(u64, Option<String>)>>,
    stop: Arc<AtomicBool>,
    _heartbeat_stop: mpsc::Sender<()>,
    waiting_timeout: Duration,
    cancel_ack_timeout: Duration,
    /// Tracked requests, in registration order (every replica member
    /// registers the same requests in the same order).
    order: Vec<String>,
    receivers: HashMap<String, Receiver>,
    /// Active (including draining) rooms owned by `receivers`, maintained only
    /// on the scheduling loop thread for replica-identical admission checks.
    active_rooms: HashMap<u64, String>,
    timeout_logged: bool,
    drain_logged_at: Option<Instant>,
    /// When the scheduling loop last reported its rooms waiting for
    /// admission to their Prefill ranks ([`DecodePeer::report_waiting`]).
    waiting_reported_at: Option<Instant>,
}

impl DecodePeer {
    /// Tell each room's Prefill ranks, at most every
    /// [`crate::PROGRESS_REPORT_INTERVAL`], that this rank still holds the
    /// rooms connected to them whose destination it has not allocated yet:
    /// their requests wait in this node's admission queue, and the Prefill
    /// ranks' bootstrap clocks restart at the report. A room announced to a
    /// deferring Prefill node is reported only once its notices arrived:
    /// before that the Prefill node waits for nothing from here. The report
    /// goes out from the scheduling loop, so it stops when the loop does.
    fn report_waiting(&mut self, now: Instant) {
        if self
            .waiting_reported_at
            .is_some_and(|at| now - at < crate::PROGRESS_REPORT_INTERVAL)
        {
            return;
        }
        self.waiting_reported_at = Some(now);
        let mut reports: BTreeMap<(String, u16, String), Vec<u64>> = BTreeMap::new();
        {
            let state = self.shared.state();
            for rid in &self.order {
                let receiver = &self.receivers[rid];
                let room = receiver.room;
                if receiver.concluded.is_some()
                    || state.rooms.get(room) != Some(TransferPoll::Bootstrapped)
                    || state.cancellations.contains_key(&room)
                    || state.awaiting_notice(room)
                {
                    continue;
                }
                let (Some(targets), Some(cache_id)) =
                    (state.targets.get(&room), state.attached_caches.get(&room))
                else {
                    continue;
                };
                for target in targets.iter() {
                    reports
                        .entry((target.host.clone(), target.port, cache_id.clone()))
                        .or_default()
                        .push(room);
                }
            }
        }
        for ((host, port, cache_id), rooms) in reports {
            for rooms in rooms.chunks(wire::MAX_REPORT_ROOMS) {
                // A full queue drops this report; the next one repeats it.
                let _ = self.shared.transport.sockets.send_coalesced(
                    &host,
                    port,
                    wire::decode_waiting_frames(&cache_id, rooms),
                );
            }
        }
    }

    /// Start the transfer engine, register the cache, open the status
    /// socket and start the threads.
    pub fn start(config: DecodeConfig) -> Result<(Self, DecodeOutbox), StartError> {
        crate::warn_if_shorter_than_reports(
            "TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT",
            config.waiting_timeout,
        );
        let cancel_ack_timeout = config
            .retirement_timeout
            .unwrap_or(DEFAULT_CANCEL_ACK_TIMEOUT);
        if cancel_ack_timeout.is_zero() {
            return Err(StartError::InvalidRetirementTimeout);
        }
        let layout = Contract::from_wire(&config.layout)?;
        let cache_id = crate::new_instance_id().map_err(StartError::CacheIdentity)?;
        let starting;
        let (incoming, messages) = mpsc::channel::<Vec<bytes::Bytes>>();
        let transport = Transport::start(&config.peer, incoming)?;
        starting = crate::StartingPeer::new(&transport);
        let shared = Arc::new(Shared {
            transport,
            state: Mutex::new(State {
                cache_id,
                ..State::default()
            }),
            local_ip: config.peer.local_ip.clone(),
            engine_rank: config.peer.engine_rank,
            arena_base: config.arena_base,
            layout_wire: config.layout,
            layout,
            tp_size: config.tp_size,
            tp_rank: config.tp_rank,
            metrics: config.peer.metrics.clone(),
            registration_replied: Condvar::new(),
            next_registration_id: AtomicU64::new(0),
        });
        let stop = starting.stop.clone();
        {
            let shared = shared.clone();
            let stop = stop.clone();
            thread::Builder::new()
                .name("ts-pd-status".to_owned())
                .spawn(move || while !stop.load(Ordering::Relaxed) {
                    match messages.recv_timeout(SOCKET_POLL) {
                        Ok(frames) if wire::is_registration_ack(&frames) => {
                            match wire::registration_ack(&frames) {
                                Ok((id, cache_id, rank)) => shared.reply_to_registration(id, &cache_id, rank, None),
                                Err(error) => tracing::error!(%error, "rejecting a malformed registration acknowledgment"),
                            }
                        }
                        Ok(frames) if wire::is_registration_reject(&frames) => {
                            match wire::registration_reject(&frames) {
                                Ok((id, cache_id, rank, reason)) => shared.reply_to_registration(id, &cache_id, rank, Some(reason)),
                                Err(error) => tracing::error!(%error, "rejecting a malformed registration rejection"),
                            }
                        }
                        Ok(frames) if wire::is_cancellation_ack(&frames) => {
                            match wire::cancellation_ack(&frames) {
                                Ok((room, cache_id, rank)) => shared.state().acknowledge_cancellation(room, &cache_id, rank),
                                Err(error) => tracing::error!(%error, "rejecting a malformed cancellation acknowledgment"),
                            }
                        }
                        Ok(frames) if wire::is_prefill_progress(&frames) => {
                            match wire::prefill_progress(&frames) {
                                Ok((rank, rooms)) => shared.state().note_prefill_progress(rank, &rooms, Instant::now()),
                                Err(error) => tracing::error!(%error, "rejecting a malformed Prefill progress report"),
                            }
                        }
                        Ok(frames) => match StatusMessage::from_frames(&frames) {
                            Ok(message) => {
                                tracing::debug!(room = message.room, status = ?message.status, "status");
                                shared.state().apply(message);
                            }
                            Err(error) => {
                                tracing::error!(%error, "rejecting a malformed Prefill status message");
                            }
                        },
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                    shared.retry_cancellations();
                })?;
        }
        let (heartbeat_stop, stopped) = mpsc::channel();
        {
            let shared = shared.clone();
            let interval = config.heartbeat_interval;
            let max_failures = config.heartbeat_max_failures.max(1);
            thread::Builder::new()
                .name("ts-pd-heartbeat".to_owned())
                .spawn(move || shared.watch(interval, max_failures, &stopped))?;
        }
        let outbox = DecodeOutbox {
            shared: shared.clone(),
            staged: Staged::default(),
        };
        starting.started();
        Ok((
            Self {
                shared,
                connect: HashMap::new(),
                stop,
                _heartbeat_stop: heartbeat_stop,
                waiting_timeout: config.waiting_timeout,
                cancel_ack_timeout,
                order: Vec::new(),
                receivers: HashMap::new(),
                active_rooms: HashMap::new(),
                timeout_logged: false,
                drain_logged_at: None,
                waiting_reported_at: None,
            },
            outbox,
        ))
    }

    /// Disconnects once the last user of the transport, including its native
    /// engine destructors and socket runtime, has finished. Drop all peer and
    /// outbox owners before waiting.
    pub fn shutdown_completion(&self) -> mpsc::Receiver<()> {
        self.shared.transport.shutdown_completion()
    }

    /// The status socket's port.
    pub fn port(&self) -> u16 {
        self.shared.transport.sockets.port()
    }

    /// The transfer engine's session id.
    pub fn session_id(&self) -> String {
        self.shared.transport.session_id()
    }

    /// The current cache incarnation, independent of its transfer address.
    pub fn cache_id(&self) -> String {
        self.shared.state().cache_id.clone()
    }

    /// Dropping a lost address's sender lets its worker drain terminal rooms
    /// and exit. A first lookup has no route yet, so retain its worker until
    /// the pending request settles; otherwise each poll could fork its FIFO.
    fn reap_connect_workers(&mut self) {
        let state = self.shared.state();
        let pending: HashSet<&str> = self
            .receivers
            .values()
            .filter(|receiver| {
                receiver.concluded.is_none() && state.awaiting_connection(receiver.room)
            })
            .map(|receiver| receiver.addr.as_str())
            .collect();
        self.connect
            .retain(|addr, _| state.routes.contains_key(addr) || pending.contains(addr.as_str()));
    }

    fn start_connection(&mut self, index: usize) -> Result<(), PdError> {
        let rid = &self.order[index];
        let receiver = self.receivers.get_mut(rid).expect("tracked");
        let PendingConnection { version, .. } = receiver.pending.take().expect("first poll");
        let room = receiver.room;
        let addr = &receiver.addr;
        {
            let mut state = self.shared.state();
            state.tracked.insert(room);
            state.rooms.update(room, TransferPoll::Bootstrapping);
        }
        if !self.connect.contains_key(addr) {
            let (sender, rooms) = mpsc::channel::<(u64, Option<String>)>();
            let shared = self.shared.clone();
            let endpoint = addr.clone();
            thread::Builder::new()
                .name("ts-pd-connect".to_owned())
                .spawn(move || {
                    while let Ok((room, version)) = rooms.recv() {
                        if let Err(reason) = shared.connect(room, &endpoint, version.as_deref()) {
                            shared.state().fail(room, reason);
                        }
                    }
                })
                .map_err(|error| PdError::Peer(error.to_string()))?;
            self.connect.insert(addr.clone(), sender);
        }
        self.connect[addr]
            .send((room, version))
            .map_err(|_| PdError::Peer("the PD connect thread stopped".to_owned()))
    }

    fn forget(&mut self, rid: &str) {
        let Some(receiver) = self.receivers.remove(rid) else {
            return;
        };
        self.active_rooms.remove(&receiver.room);
        self.order.retain(|tracked| tracked != rid);
        let mut state = self.shared.state();
        state.rooms_by_rid.remove(rid);
        if receiver.pending.is_none() {
            state.clear(receiver.room, &receiver.addr);
        }
    }
}

impl Drop for DecodePeer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        state.tracked.clear();
        state.rooms_by_rid.clear();
        drop(state);
        self.shared.registration_replied.notify_all();
    }
}

/// `host:port`, with an IPv6 host in brackets (`join_host_port`).
pub(crate) fn join_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

impl TransferPeer for DecodePeer {
    fn register(&mut self, rid: &str, bootstrap: &BootstrapInfo) -> Result<(), PdError> {
        self.register_at_route(rid, bootstrap, None)
    }

    fn register_at_route(
        &mut self,
        rid: &str,
        bootstrap: &BootstrapInfo,
        version: Option<String>,
    ) -> Result<(), PdError> {
        let room = bootstrap.room;
        if self.receivers.contains_key(rid) {
            return Err(PdError::Peer(format!(
                "request {rid} is already registered with the Decode transfer peer"
            )));
        }
        if let Some(existing) = self.active_rooms.get(&room) {
            return Err(PdError::Peer(format!(
                "bootstrap room {room} for request {rid} is already active for request {existing}"
            )));
        }
        self.reap_connect_workers();
        let addr = join_host_port(&bootstrap.host, bootstrap.port);
        let vote = {
            let mut state = self.shared.state();
            // Block cache release immediately, but leave the room inactive
            // until the first poll agrees to connect on every rank.
            state.rooms_by_rid.insert(rid.to_owned(), room);
            if state.retiring.contains_key(&room) {
                BootstrapVote::RoomConflict
            } else {
                BootstrapVote::Connect
            }
        };
        self.receivers.insert(
            rid.to_owned(),
            Receiver {
                room,
                pending: Some(PendingConnection { vote, version }),
                addr,
                started: Instant::now(),
                noticed: None,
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
            self.reap_connect_workers();
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let mut polls = Vec::with_capacity(self.order.len());
        {
            let mut state = self.shared.state();
            for rid in &self.order {
                let receiver = self.receivers.get_mut(rid).expect("tracked");
                if let Some(pending) = &receiver.pending {
                    polls.push(pending.vote as i64);
                    continue;
                }
                // An announced room is reported connecting until its
                // Prefill ranks' notices arrived; they restart its wait.
                let awaiting_notice = state.awaiting_notice(receiver.room);
                if !awaiting_notice && state.announced.contains(&receiver.room) {
                    receiver.noticed.get_or_insert(now);
                }
                // Until its notices arrive, an announced room waits for the
                // Prefill node's queue and computation, restarted by its
                // progress reports. After them, and from registration under
                // early allocation, it waits for this node's own admission,
                // restarted whenever this rank admits another room. A room
                // still connecting is not in that queue yet.
                let admission_since = if awaiting_notice {
                    state.prefill_wait_start(receiver.room, receiver.started)
                } else {
                    let since = receiver.noticed.unwrap_or(receiver.started);
                    match state.admitted_at {
                        Some(at)
                            if state.rooms.get(receiver.room)
                                == Some(TransferPoll::Bootstrapped) =>
                        {
                            at.max(since)
                        }
                        _ => since,
                    }
                };
                let poll = match receiver.concluded {
                    Some(TransferPoll::Success)
                        if state.rooms.get(receiver.room) == Some(TransferPoll::Failed) =>
                    {
                        TransferPoll::Failed
                    }
                    Some(poll) => poll,
                    None => match state
                        .rooms
                        .get(receiver.room)
                        .unwrap_or(TransferPoll::Failed)
                    {
                        status @ (TransferPoll::Success | TransferPoll::Failed) => {
                            receiver.concluded = Some(status);
                            status
                        }
                        TransferPoll::Bootstrapping | TransferPoll::Bootstrapped
                            if now - admission_since >= self.waiting_timeout =>
                        {
                            state.rooms.record_failure(
                                receiver.room,
                                "Decode timed out before publishing its cache manifest".to_owned(),
                            );
                            if let Some(metrics) = &self.shared.metrics {
                                metrics.record_timeout("waiting_for_admission");
                            }
                            receiver.concluded = Some(TransferPoll::Failed);
                            TransferPoll::Failed
                        }
                        TransferPoll::WaitingForInput => {
                            // The Prefill node's queue, computation and
                            // transfer: restarted by its progress reports,
                            // which stop once the transfer starts.
                            let waited = state
                                .waiting_since
                                .get(&receiver.room)
                                .map(|&since| now - state.prefill_wait_start(receiver.room, since));
                            match waited {
                                Some(waited) if waited >= self.waiting_timeout => {
                                    if !self.timeout_logged {
                                        self.timeout_logged = true;
                                        tracing::warn!(
                                            "Some requests never received their KV after \
                                             bootstrapping, and their Prefill ranks stopped \
                                             reporting progress on them. \
                                             TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT bounds \
                                             that silence and the transfer itself."
                                        );
                                    }
                                    state.rooms.record_failure(
                                        receiver.room,
                                        format!(
                                            "Request {} timed out after {:.1}s in \
                                             TransferPoll.WaitingForInput",
                                            receiver.room,
                                            waited.as_secs_f64()
                                        ),
                                    );
                                    if let Some(metrics) = &self.shared.metrics {
                                        metrics.record_timeout("waiting_for_input");
                                    }
                                    receiver.concluded = Some(TransferPoll::Failed);
                                    TransferPoll::Failed
                                }
                                _ => TransferPoll::WaitingForInput,
                            }
                        }
                        TransferPoll::Bootstrapped if awaiting_notice => {
                            TransferPoll::Bootstrapping
                        }
                        status => status,
                    },
                };
                polls.push(poll as i64);
            }
        }
        let agreed = if replica.size() > 1 {
            mesh.all_reduce(replica, &polls, Reduce::Min)?
        } else {
            polls
        };

        let mut retired = Vec::with_capacity(self.order.len());
        let mut has_failure = false;
        for (rid, &poll) in self.order.iter().zip(&agreed) {
            if poll != TransferPoll::Failed as i64 {
                retired.push(RETIRED);
                continue;
            }
            has_failure = true;
            let receiver = self.receivers.get_mut(rid).expect("tracked");
            receiver.concluded = Some(TransferPoll::Failed);
            let room = receiver.room;
            self.shared.cancel(room);
            let state = self.shared.state();
            let vote = if state.cancellation_retired(room) {
                RETIRED
            } else if state.cancellations[&room]
                .first_send_at
                .is_some_and(|sent| now.saturating_duration_since(sent) >= self.cancel_ack_timeout)
            {
                ACK_TIMEOUT
            } else {
                WAIT
            };
            retired.push(vote);
        }
        if replica.size() > 1 && has_failure {
            retired = mesh.all_reduce(replica, &retired, Reduce::Min)?;
        }

        let mut events = Vec::new();
        let mut ended = Vec::new();
        for (index, (&poll, &retired)) in agreed.iter().zip(&retired).enumerate() {
            let rid = &self.order[index];
            let receiver = self.receivers.get_mut(rid).expect("tracked");
            if poll == BootstrapVote::Connect as i64 {
                self.start_connection(index)?;
                continue;
            }
            if poll == BootstrapVote::RoomConflict as i64 {
                let room = receiver.room;
                tracing::warn!(rid, room, "PD bootstrap failed on a retiring room");
                events.push(PdEvent::BootstrapFailed {
                    rid: rid.clone(),
                    room,
                });
                events.push(PdEvent::Stopped(rid.clone()));
                ended.push(rid.clone());
                continue;
            }
            // A pre-connect abort has no remote work to retire. Report the
            // ordinary failure and stop in this poll without sending Cancel.
            let poll = if poll == BootstrapVote::Cancelled as i64 {
                TransferPoll::Failed
            } else {
                TransferPoll::from_wire(poll).unwrap_or(TransferPoll::Failed)
            };
            if receiver.local == TransferPoll::Bootstrapping && poll == TransferPoll::Bootstrapped {
                receiver.local = TransferPoll::Bootstrapped;
                events.push(PdEvent::Bootstrapped(rid.clone()));
            } else if poll == TransferPoll::Failed {
                if receiver.local != TransferPoll::Failed {
                    receiver.local = TransferPoll::Failed;
                    receiver.draining = Some(Draining {
                        rid: rid.clone(),
                        room: receiver.room,
                        since: now,
                    });
                    let reason = self
                        .shared
                        .state()
                        .rooms
                        .failure(receiver.room)
                        .map(str::to_owned);
                    tracing::warn!(
                        rid,
                        room = receiver.room,
                        bootstrap_room = receiver.room,
                        rank = self.shared.engine_rank,
                        reason,
                        "event=ts_decode_kv_transfer_failed"
                    );
                    events.push(PdEvent::Failed(rid.clone()));
                }
                if retired == ACK_TIMEOUT {
                    self.shared.record_timeout_release(
                        receiver.draining.as_ref().expect("failed receive"),
                        now,
                        self.cancel_ack_timeout,
                        replica.index() == 0,
                    );
                }
                if retired != WAIT {
                    events.push(PdEvent::Stopped(rid.clone()));
                    ended.push(rid.clone());
                }
            } else if receiver.local == TransferPoll::Bootstrapped && poll == TransferPoll::Success
            {
                receiver.local = TransferPoll::Success;
                let mut state = self.shared.state();
                let landed = state.landed.remove(&receiver.room).unwrap_or_default();
                let cached_tokens = state.cached_tokens.remove(&receiver.room).unwrap_or(0);
                let request_pool_index =
                    *state.admissions.get(&receiver.room).ok_or_else(|| {
                        PdError::Peer(format!("{rid}'s KV landed before its pages were admitted"))
                    })?;
                // A room lands only with its first token (`State::apply`).
                let bootstrap_token = landed.bootstrap_token.ok_or_else(|| {
                    PdError::Peer(format!("{rid}'s KV landed without its first token"))
                })?;
                let wait_started = state.waiting_since.get(&receiver.room).copied();
                drop(state);
                let kv_ready_at = (SystemTime::now(), Instant::now());
                if replica.index() == 0 {
                    if let (Some(metrics), Some(started)) = (&self.shared.metrics, wait_started) {
                        let waited = kv_ready_at.1.duration_since(started);
                        metrics.observe_decode_kv_wait(waited.as_secs_f64());
                    }
                }
                tracing::info!(
                    rid,
                    bootstrap_room = receiver.room,
                    rank = self.shared.engine_rank,
                    cached_tokens,
                    output_tokens = 1,
                    "event=ts_decode_kv_transfer_success"
                );
                events.push(PdEvent::RemotePrefillDone(RemotePrefill {
                    rid: rid.clone(),
                    bootstrap_token,
                    cached_tokens,
                    bootstrap_logprob: landed.bootstrap_logprob,
                    bootstrap_topk_row: landed.bootstrap_topk_row,
                    spec_candidate_ids: landed.spec_candidate_ids,
                    draft_bootstrap: landed.draft_bootstrap,
                    request_pool_index,
                    kv_ready_at,
                }));
                ended.push(rid.clone());
            }
        }
        for rid in ended {
            self.forget(&rid);
        }
        self.reap_connect_workers();
        let stalled = stalled_drains(
            self.order
                .iter()
                .filter_map(|rid| self.receivers[rid].draining.as_ref()),
            &mut self.drain_logged_at,
            now,
        );
        if !stalled.is_empty() {
            self.shared
                .transport
                .report_retirement_stall("pd_receive", &stalled);
        }
        self.report_waiting(now);
        Ok(events)
    }

    fn record_usage(
        &mut self,
        _rid: &str,
        _cached_tokens: i64,
        _bootstrap_logprob: Option<f64>,
        _bootstrap_topk_row: Option<&[u8]>,
    ) {
    }

    fn has_in_flight(&self) -> bool {
        !self.order.is_empty()
    }

    fn has_room(&self, room: u64) -> bool {
        self.active_rooms.contains_key(&room)
    }

    fn cancel(&mut self, rid: &str) {
        if let Some(receiver) = self.receivers.get_mut(rid) {
            if let Some(pending) = &mut receiver.pending {
                if pending.vote == BootstrapVote::Connect {
                    pending.vote = BootstrapVote::Cancelled;
                }
                return;
            }
            receiver.concluded = Some(TransferPoll::Failed);
            self.shared.cancel(receiver.room);
        }
    }

    /// The decode node has no encoder to wait on.
    fn abort_room(&mut self, _: &str, _: u64) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn success(room: u64, prefill_rank: i64, bootstrap_token: i64) -> StatusMessage {
        StatusMessage {
            room,
            status: TransferPoll::Success,
            prefill_rank,
            bootstrap_token,
            spec_candidate_ids: None,
            cached_tokens: 0,
            bootstrap_logprob: None,
            bootstrap_topk_row: None,
            draft_bootstrap: None,
        }
    }

    fn route() -> PrefillRoute {
        PrefillRoute {
            target_tp_ranks: vec![0, 1],
            dummy_tp_ranks: Vec::new(),
            expected_prefill_ranks: vec![0, 1],
            prefill_dp_size: 1,
            deferred: false,
        }
    }

    /// Track `room` and connect it to Prefill ranks 0 and 1 at `addr`.
    fn connected(state: &mut State, room: u64, addr: &str) {
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapping);
        assert!(state.attach(room, addr, &route(), Arc::new(Vec::new())));
    }

    #[test]
    fn a_notice_is_kept_before_the_connection_and_needs_every_expected_rank() {
        let mut state = State::default();
        let deferred = PrefillRoute {
            deferred: true,
            ..route()
        };
        // Both ranks' notices arrive while the room still connects: they do
        // not connect it, and it needs none once connected.
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Bootstrapping);
        for rank in [0, 1] {
            state.apply(StatusMessage::bare(1, TransferPoll::Bootstrapped, rank));
        }
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Bootstrapping));
        assert!(state.attach(1, "p:1", &deferred, Arc::new(Vec::new())));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Bootstrapped));
        assert!(!state.awaiting_notice(1));
        // One rank's notice is not enough.
        state.tracked.insert(2);
        state.rooms.update(2, TransferPoll::Bootstrapping);
        assert!(state.attach(2, "p:1", &deferred, Arc::new(Vec::new())));
        state.apply(StatusMessage::bare(2, TransferPoll::Bootstrapped, 0));
        assert!(state.awaiting_notice(2));
        state.apply(StatusMessage::bare(2, TransferPoll::Bootstrapped, 1));
        assert!(!state.awaiting_notice(2));
        // A room of a node that allocates early waits for none.
        connected(&mut state, 3, "p:1");
        assert!(!state.awaiting_notice(3));
    }

    #[test]
    fn a_room_lands_with_the_first_token_any_rank_carried() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.apply(success(1, 1, -1));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Bootstrapped));
        state.apply(success(1, 0, 7));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Success));
        assert_eq!(state.landed[&1].bootstrap_token, Some(7));
    }

    #[test]
    fn the_first_available_token_is_used_when_other_writers_finish() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.apply(success(1, 0, 7));
        state.apply(success(1, 1, 8));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Success));
        assert_eq!(state.landed[&1].bootstrap_token, Some(7));
    }

    #[test]
    fn replaying_a_tokenless_success_does_not_fail_a_landed_room() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.apply(success(1, 0, 7));
        state.apply(success(1, 1, -1));
        state.apply(success(1, 1, -1));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Success));
        assert_eq!(state.landed[&1].bootstrap_token, Some(7));
    }

    #[test]
    fn a_later_rank_can_supply_the_proposals_with_their_probabilities() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        let mut first = success(1, 0, 7);
        first.spec_candidate_ids = Some(vec![7, 8]);
        state.apply(first);
        let mut last = success(1, 1, 7);
        last.spec_candidate_ids = Some(vec![7, 9]);
        last.draft_bootstrap = Some(bytes::Bytes::from_static(&[0; 41]));
        state.apply(last.clone());
        let landed = &state.landed[&1];
        assert_eq!(landed.spec_candidate_ids, last.spec_candidate_ids);
        assert_eq!(landed.draft_bootstrap, last.draft_bootstrap);
    }

    #[test]
    fn replaying_success_preserves_the_other_ranks_metadata() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        let mut first = success(1, 0, 7);
        first.spec_candidate_ids = Some(vec![4, 5]);
        first.bootstrap_logprob = Some(-0.5);
        first.bootstrap_topk_row = Some(vec![3; 16]);
        state.apply(first);
        state.apply(success(1, 1, 7));
        state.apply(success(1, 1, 7));
        let landed = &state.landed[&1];
        assert_eq!(landed.spec_candidate_ids, Some(vec![4, 5]));
        assert_eq!(landed.bootstrap_logprob, Some(-0.5));
        assert_eq!(landed.bootstrap_topk_row, Some(vec![3; 16]));
    }

    #[test]
    fn a_rank_contributes_only_its_first_success_before_landing() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.apply(success(1, 1, -1));
        let mut replay = success(1, 1, 9);
        replay.cached_tokens = 512;
        replay.spec_candidate_ids = Some(vec![2]);
        state.apply(replay);
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Bootstrapped));
        let mut last = success(1, 0, 7);
        last.cached_tokens = 128;
        state.apply(last);
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Success));
        assert_eq!(state.landed[&1].bootstrap_token, Some(7));
        assert_eq!(state.landed[&1].spec_candidate_ids, None);
        assert_eq!(state.cached_tokens[&1], 128);
    }

    #[test]
    fn a_landing_without_a_valid_first_token_fails_the_room() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.apply(success(1, 0, -1));
        state.apply(success(1, 1, -1));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
        assert!(state.rooms.failure(1).unwrap().contains("first token"));
        connected(&mut state, 2, "prefill:80");
        state.apply(success(2, 0, i64::from(i32::MAX) + 1));
        assert_eq!(state.rooms.get(2), Some(TransferPoll::Failed));
    }

    #[test]
    fn a_forgotten_room_is_not_brought_back() {
        let mut state = State::default();
        connected(&mut state, 1, "prefill:80");
        state.clear(1, "prefill:80");
        // A late report, failure or connection of the room changes nothing.
        state.apply(success(1, 0, 7));
        state.fail(1, "late");
        assert!(!state.attach(1, "prefill:80", &route(), Arc::new(Vec::new())));
        assert_eq!(state.rooms.get(1), None);
        assert!(state.expected.is_empty());
        assert!(state.targets.is_empty());
        assert!(state.pending.is_empty() && state.landed.is_empty());
    }

    #[test]
    fn a_late_connection_does_not_revive_a_failed_room() {
        let mut state = State::default();
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Bootstrapping);
        state.fail(1, "bootstrap failed");
        assert!(!state.attach(1, "prefill:80", &route(), Arc::new(Vec::new())));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
        assert!(state.targets.is_empty());
    }

    #[test]
    fn failure_and_lost_routes_do_not_replace_cancellation_acknowledgments() {
        let mut state = State {
            cache_id: "cache".to_owned(),
            ..State::default()
        };
        connected(&mut state, 1, "prefill:80");
        state.targets.insert(
            1,
            Arc::new(
                (0..2)
                    .map(|rank| Target {
                        host: "prefill".to_owned(),
                        port: 80,
                        rank,
                        is_dummy: false,
                    })
                    .collect(),
            ),
        );
        state.admissions.insert(1, 3);
        state.apply(StatusMessage::bare(1, TransferPoll::Failed, 0));
        state.cancellations.insert(
            1,
            Cancellation {
                cache_id: "cache".to_owned(),
                ..Cancellation::default()
            },
        );
        assert!(!state.cancellation_retired(1));
        state.acknowledge_cancellation(1, "cache", 0);
        assert!(!state.cancellation_retired(1));
        state.lose_node("prefill:80");
        assert!(!state.cancellation_retired(1));
        state.apply(success(1, 1, 7));
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
        assert!(!state.cancellation_retired(1));
        state.acknowledge_cancellation(1, "cache", 1);
        assert!(state.cancellation_retired(1));
    }

    #[test]
    fn cancellation_needs_every_target_including_dummy_and_the_current_cache() {
        let mut state = State {
            cache_id: "current".to_owned(),
            ..State::default()
        };
        connected(&mut state, 1, "prefill:80");
        state.targets.insert(
            1,
            Arc::new(vec![
                Target {
                    rank: 0,
                    host: "p0".to_owned(),
                    port: 1,
                    is_dummy: false,
                },
                Target {
                    rank: 1,
                    host: "p1".to_owned(),
                    port: 2,
                    is_dummy: true,
                },
            ]),
        );
        state.admissions.insert(1, 7);
        state.cancellations.insert(
            1,
            Cancellation {
                cache_id: "current".to_owned(),
                ..Cancellation::default()
            },
        );
        state.acknowledge_cancellation(1, "old", 0);
        state.acknowledge_cancellation(1, "current", 9);
        assert!(!state.cancellation_retired(1));
        state.acknowledge_cancellation(1, "current", 0);
        state.acknowledge_cancellation(1, "current", 0);
        state.apply(success(1, 1, 7));
        assert!(!state.cancellation_retired(1));
        assert_ne!(state.rooms.get(1), Some(TransferPoll::Success));
        state.acknowledge_cancellation(1, "current", 1);
        assert!(state.cancellation_retired(1));
        state.clear(1, "prefill:80");
        state.acknowledge_cancellation(1, "current", 0);
        assert!(state.cancellations.is_empty());
    }

    #[test]
    fn a_cancellation_is_acknowledged_for_the_cache_its_route_registered() {
        let mut state = State {
            cache_id: "fresh".to_owned(),
            ..State::default()
        };
        connected(&mut state, 1, "prefill:80");
        state.targets.insert(
            1,
            Arc::new(vec![Target {
                rank: 0,
                host: "p0".to_owned(),
                port: 1,
                is_dummy: false,
            }]),
        );
        state.admissions.insert(1, 3);
        state.cancellations.insert(
            1,
            Cancellation {
                cache_id: "replaced".to_owned(),
                ..Cancellation::default()
            },
        );
        state.acknowledge_cancellation(1, "fresh", 0);
        assert!(!state.cancellation_retired(1));
        state.acknowledge_cancellation(1, "replaced", 0);
        assert!(state.cancellation_retired(1));
    }

    #[test]
    fn cancelling_before_admission_blocks_a_late_connection_without_waiting_for_ack() {
        let mut state = State::default();
        state.tracked.insert(1);
        state.cancellations.insert(1, Cancellation::default());
        assert!(state.cancellation_retired(1));
        assert!(!state.attach(1, "prefill:80", &route(), Arc::new(Vec::new())));
        assert!(state.targets.is_empty());
    }

    #[test]
    fn losing_a_node_keeps_another_whose_address_extends_its_own() {
        let mut state = State::default();
        for (room, addr) in [(1, "host:80"), (2, "host:8000")] {
            connected(&mut state, room, addr);
            state
                .connections
                .insert((addr.to_owned(), 0, vec![0, 1]), Arc::new(Vec::new()));
        }
        assert_eq!(state.lose_node("host:80"), 1);
        assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
        assert_eq!(state.rooms.get(2), Some(TransferPoll::Bootstrapped));
        let kept: Vec<&str> = state
            .connections
            .keys()
            .map(|(addr, _, _)| addr.as_str())
            .collect();
        assert_eq!(kept, ["host:8000"]);
    }
}

#[cfg(test)]
#[path = "../tests/unit/decode_lifecycle.rs"]
mod lifecycle_tests;
