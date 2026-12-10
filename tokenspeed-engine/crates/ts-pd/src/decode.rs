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
        CANCEL_RETRY_INTERVAL, DRAIN_STALL, OBSERVE_DIAGNOSTICS,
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
    /// Maximum wait in each phase: registration through manifest publication,
    /// then publication through KV arrival. Failure still waits for write
    /// retirement; a failed receive still unretired after another such wait
    /// revokes the transfer engine (`Shared::revoke`).
    pub waiting_timeout: Duration,
    /// How long a failed receive's room may wait for its cancellation
    /// acknowledgments before it counts in the pinned-rooms gauge, on every
    /// transport. When no revocation can fence the writers — the transport
    /// cannot, a revocation failed, could not start, or ran past this same
    /// budget — nothing in this process can prove no Prefill write still
    /// reaches the pages, and the rank also logs them
    /// (`ts_decode_pinned_pages`); withdrawing or restarting the instance is
    /// the supervisor's decision. The first acknowledgment from each Prefill
    /// target restarts the room's clock, so a room being worked through a
    /// queue is not counted; retransmissions add nothing, and traffic on other
    /// rooms is not progress, since their pages stay unreclaimable all the
    /// same. The same budget also bounds a revocation that never returns, even
    /// once no room is left to drain: it holds the rank out of service (no
    /// room connects, the cache is not released). On a transport whose
    /// deregistration fences writes, this must exceed `waiting_timeout`;
    /// startup rejects a smaller value. Zero disables both this bound and
    /// that one.
    pub pinned_timeout: Duration,
    /// Optional deadline after a failed receive starts draining. Expiry
    /// fails the engine; it never authorizes reuse of unfenced destination pages.
    pub retirement_timeout: Option<Duration>,
    /// How often the Prefill nodes' health is checked.
    pub heartbeat_interval: Duration,
    /// Failed checks in a row after which a Prefill node counts as lost.
    pub heartbeat_max_failures: u32,
}

/// One target's first acknowledgment of a room's cancellation, for the log
/// its caller writes after releasing the state lock.
struct CancellationAck {
    room: u64,
    prefill_rank: i64,
    acknowledged: usize,
    targets: usize,
}

/// The acknowledgment event, written after the state lock is released.
fn log_cancellation_ack(ack: &CancellationAck) {
    tracing::info!(
        room = ack.room,
        prefill_rank = ack.prefill_rank,
        acknowledged = ack.acknowledged,
        targets = ack.targets,
        "event=ts_decode_cancellation_ack"
    );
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

/// The first valid value each Prefill rank reported for a room.
#[derive(Debug, Clone, Default)]
struct Landed {
    bootstrap_token: Option<i32>,
    spec_candidate_ids: Option<Vec<i32>>,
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
    /// The room's first cancellation attempt. A drain's budget starts no
    /// earlier than this, so a send delayed behind other traffic still leaves
    /// the acknowledgment a full window from the attempt; a failed enqueue is
    /// retried within the pacing interval.
    sent: Option<Instant>,
    /// The last send attempt, which paces retransmissions.
    resent_at: Option<Instant>,
}

#[derive(Default)]
struct State {
    /// Changes whenever the cache is restored, even if its address is reused.
    cache_id: String,
    rooms: RoomTable,
    /// The rooms of the requests the scheduling loop tracks. Only these
    /// keep state: a late report, connection or admission of a room the
    /// loop forgot must not bring it back.
    tracked: HashSet<u64>,
    /// When each failed room was recorded, for a frozen round to start its
    /// drain without resetting the bound when the loop resumes.
    failed_since: HashMap<u64, Instant>,
    /// The tracked requests' rooms, by request.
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
    cancellations: HashMap<u64, Cancellation>,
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
    /// A revocation is replacing the transfer engine ([`Shared::revoke`]):
    /// no room connects, and the cache is not released, until it finished.
    revoking: bool,
    /// The cache identities whose engine a failed revocation left
    /// registered, whose keys may still reach the cache: a non-empty set means
    /// the rank never releases its cache. A failed deregistration has also
    /// already disconnected that engine's peer sessions while leaving its
    /// range advertised, so peers may still attempt writes the transport can
    /// no longer refuse. Only the rooms whose manifests named one of these
    /// engines lack a fence; rooms under a later engine can still be retired
    /// by a later revocation.
    unfenced_caches: HashSet<String>,
    /// When a failed revocation may be tried again.
    revocation_not_before: Option<Instant>,
    /// When the running revocation began, for [`DecodePeer::check_pinned`]: a
    /// replacement whose native calls never return fences nothing either.
    revocation_started: Option<Instant>,
    /// Whether an attempt since the last one that got as far as replacing the
    /// transport could not create the fresh engine or never reached a
    /// conclusion (`ts_decode_revocation_not_started`). A rank that cannot
    /// start a revocation has no fence to offer, whatever its transport
    /// claims.
    revocation_start_failed: bool,
    /// When each room's cancellation was last acknowledged, by the first ack
    /// of each Prefill rank (retransmissions add nothing). That first ack
    /// restarts the room's pinned clock; another room's traffic never does,
    /// because a rank still serving other requests must not hide pages that
    /// no write fence protects ([`DecodePeer::check_pinned`]).
    last_cancellation_ack: HashMap<u64, Instant>,
    /// Rooms whose manifests named a transfer engine that was replaced and
    /// deregistered: no remote write reaches their pages any more.
    revoked: HashSet<u64>,
    /// The engines revocations replaced, kept for the peer's lifetime. Each
    /// keeps its session (host and RPC port) bound to an engine without the
    /// cache registered: a revoked writer that resolves its old session
    /// again cannot reach a later engine that reused the port.
    revoked_engines: Vec<Arc<ts_mooncake::Engine>>,
}

impl State {
    /// Fail a tracked room; an untracked one has nothing to fail.
    fn fail(&mut self, room: u64, reason: impl Into<String>) {
        if !self.tracked.contains(&room) {
            return;
        }
        self.record_failure(room, reason);
        self.rooms.update(room, TransferPoll::Failed);
    }

    /// Record a room failure and the instant it was observed, so every drain
    /// starts its budget from that instant.
    fn record_failure(&mut self, room: u64, reason: impl Into<String>) {
        self.rooms.record_failure(room, reason);
        self.failed_since.entry(room).or_insert_with(Instant::now);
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

    /// Apply one Prefill rank's report.
    fn apply(&mut self, message: StatusMessage) {
        let room = message.room;
        if !self.tracked.contains(&room) || self.cancellations.contains_key(&room) {
            tracing::debug!(room, prefill_rank = message.prefill_rank, status = ?message.status, "ignoring late transfer status");
            return;
        }
        match message.status {
            TransferPoll::Success => {
                let Some(expected) = self.expected.get(&room).cloned() else {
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
                let responses = self.responses.entry(room).or_default();
                responses.insert(message.prefill_rank);
                let arrived = responses.clone();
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
                    pending.spec_candidate_ids.get_or_insert(ids);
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

    fn acknowledge_cancellation(
        &mut self,
        room: u64,
        cache_id: &str,
        rank: i64,
    ) -> Option<CancellationAck> {
        let targets = self
            .targets
            .get(&room)
            .filter(|targets| targets.iter().any(|target| target.rank == rank))?;
        let target_count = targets.len();
        let cancellation = self
            .cancellations
            .get_mut(&room)
            .filter(|cancellation| cancellation.cache_id == cache_id)?;
        if cancellation.acknowledged.insert(rank) {
            // A Prefill rank is alive and retired its writes for this room.
            self.last_cancellation_ack.insert(room, Instant::now());
            return Some(CancellationAck {
                room,
                prefill_rank: rank,
                acknowledged: cancellation.acknowledged.len(),
                targets: target_count,
            });
        }
        None
    }

    fn cancellation_retired(&self, room: u64) -> bool {
        let Some(cancellation) = self.cancellations.get(&room) else {
            return false;
        };
        // No manifest ever named these pages. The state lock excludes a
        // concurrent admission, which also checks the cancellation marker.
        // An admission is recorded only with the targets it is sent to, and
        // the same lock clears both, so a missing target set is never a
        // reason to call the pages retired: it withholds retirement like any
        // unacknowledged writer.
        !self.admissions.contains_key(&room)
            || self.revoked.contains(&room)
            || self.targets.get(&room).is_some_and(|targets| {
                targets
                    .iter()
                    .all(|target| cancellation.acknowledged.contains(&target.rank))
            })
    }

    /// How long the running revocation has run, if one is running: both
    /// [`DecodePeer::check_pinned`] and [`DecodePeer::check_revocation_hang`]
    /// bound it by the same budget. `revoking` and `revocation_started` are
    /// set and cleared together, so an absent start means no running
    /// revocation.
    fn revocation_age(&self, now: Instant) -> Option<Duration> {
        self.revocation_started
            .filter(|_| self.revoking)
            .map(|started| now.saturating_duration_since(started))
    }

    /// The Prefill node at bootstrap address `addr` is lost: forget its
    /// route and its connections, and fail its unfinished rooms. Returns how
    /// many failed.
    fn lose_node(&mut self, addr: &str) -> usize {
        self.connections
            .retain(|(connected, _, _), _| connected != addr);
        self.routes.remove(addr);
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
        self.cancellations.remove(&room);
        self.last_cancellation_ack.remove(&room);
        self.announced.remove(&room);
        self.notices.remove(&room);
        self.revoked.remove(&room);
        if let Some(rooms) = self.addr_rooms.get_mut(addr) {
            rooms.remove(&room);
        }
        self.failed_since.remove(&room);
    }
}

/// A running revocation ([`Shared::revoke`]). [`Shared::revoke`] ends it in
/// the critical section that marks the rooms it fenced, so no room can retire
/// in between; dropping one it did not end (no fresh engine, or a panic,
/// also while unwinding) ends it having fenced nothing.
struct Revocation {
    shared: Arc<Shared>,
    /// When another revocation may start unless this one succeeds.
    retry_at: Instant,
    /// Whether [`Revocation::end`] ran.
    ended: bool,
    /// The cache identity whose engine this attempt replaced, once
    /// [`Transport::install_engine`] ran. An attempt that unwinds after this
    /// left the replaced engine possibly registered without a deregistration
    /// proving it can no longer write.
    replaced_cache_id: Option<String>,
}

impl Revocation {
    /// Clear [`State::revoking`] in `state`, the lock its caller holds;
    /// `retry_at` is when another revocation may start.
    fn end(&mut self, state: &mut State, retry_at: Option<Instant>) {
        state.revoking = false;
        state.revocation_started = None;
        state.revocation_not_before = retry_at;
        self.shared.revocation_finished.notify_all();
        self.ended = true;
    }
}

impl Drop for Revocation {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        // Must not panic while unwinding: take the lock even if poisoned.
        let shared = self.shared.clone();
        let mut state = shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // An attempt that never reached a conclusion — its thread failed to
        // start, or it unwound. If it had already installed its fresh engine,
        // the rank still offers a fence for rooms under that engine; only the
        // cache identity it replaced is unfenced, because it was never
        // deregistered. Otherwise it could not start a revocation at all:
        // count it so the rooms it cannot retire are still reported instead
        // of waiting for an attempt that never finishes
        // (`DecodePeer::check_pinned`).
        match self.replaced_cache_id.as_ref() {
            Some(cache_id) => {
                state.unfenced_caches.insert(cache_id.clone());
            }
            None => {
                state.revocation_start_failed = true;
            }
        }
        let retry_at = self.retry_at;
        self.end(&mut state, Some(retry_at));
    }
}

struct Shared {
    transport: Arc<Transport>,
    state: Mutex<State>,
    local_ip: String,
    engine_rank: i64,
    /// [`Self::engine_rank`] as the metrics label, formatted once: the
    /// gauges report it every round.
    engine_rank_label: String,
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
    /// Signaled when a revocation finished.
    revocation_finished: Condvar,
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
            if !state.awaiting_connection(room) || state.revoking || state.cache_id != cache_id {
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

    /// Queue cancellation on the same sockets as registration and manifests.
    /// Retrying an unacknowledged request is safe and does not block the loop.
    fn cancel(&self, room: u64) {
        let mut state = self.state();
        if !state.tracked.contains(&room) {
            return;
        }
        // Pace retransmissions before any bookkeeping: a polling round's
        // failure branch and the recovery tail both call this, and an attempt
        // within the last second needs no state change or allocation.
        if state.cancellations.get(&room).is_some_and(|cancellation| {
            cancellation
                .resent_at
                .is_some_and(|at| at.elapsed() < CANCEL_RETRY_INTERVAL)
        }) {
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
        let cancellation = state
            .cancellations
            .entry(room)
            .or_insert_with(|| Cancellation {
                cache_id,
                ..Cancellation::default()
            });
        let now = Instant::now();
        cancellation.sent.get_or_insert(now);
        cancellation.resent_at = Some(now);
        let acknowledged_ranks = cancellation.acknowledged.clone();
        let acknowledged = acknowledged_ranks.len();
        let frames = wire::cancellation_frames(room, &cancellation.cache_id);
        if let Some(targets) = state.targets.get(&room) {
            // A rank that acknowledged already retired its writes; only the
            // rest need another request.
            for target in targets
                .iter()
                .filter(|target| !acknowledged_ranks.contains(&target.rank))
            {
                // A full queue is retried on the next cancellation poll.
                let _ = self.transport.sockets.send_coalesced(
                    &target.host,
                    target.port,
                    frames.clone(),
                );
            }
            let target_count = targets.len();
            drop(state);
            tracing::debug!(
                room,
                acknowledged,
                targets = target_count,
                "attempted KV cancellation"
            );
        }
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
        // Existing rooms retain their targets and retirement fences. Only new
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
            let state = self
                .revocation_finished
                .wait_while(self.state(), |state| state.revoking)
                .expect("the PD state lock is poisoned");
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
        if state.revoking || state.cache_id != cache_id {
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
            // The cache the room's route registered: after a revocation the
            // current one is unknown to Prefill until a room registers it.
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

    /// The recovery entry for a failed receive whose writers did not all
    /// acknowledge its cancellation within the receive budget: the Prefill
    /// rank died or restarted, or a write of its may still be in flight.
    /// Starts [`Shared::revoke`] off the scheduling loop unless one runs, a
    /// failed one is cooling down for `retry_after`, or the transport cannot
    /// fence remote writers (the pages then stay pinned, as logged).
    fn start_revocation(self: &Arc<Self>, now: Instant, retry_after: Duration) {
        if !self.transport.deregistration_fences_writes() {
            return;
        }
        // Compute the cooldown before marking the rank revoking: a bound that
        // cannot be scheduled must not leave a revocation that starts and
        // ends nowhere.
        let Some(retry_at) = now.checked_add(retry_after) else {
            tracing::error!(
                rank = self.engine_rank,
                retry_s = retry_after.as_secs_f64(),
                detail = "the revocation retry bound is unschedulable",
                "event=ts_decode_revocation_not_started"
            );
            return;
        };
        {
            let mut state = self.state();
            if state.revoking || state.revocation_not_before.is_some_and(|at| now < at) {
                return;
            }
            state.revoking = true;
            // Stamp the actual start, not the round's captured instant: a
            // long round (collectives, control handling) must not age a
            // revocation it only just started.
            state.revocation_started = Some(Instant::now());
        }
        let mut revocation = Revocation {
            shared: self.clone(),
            retry_at,
            ended: false,
            replaced_cache_id: None,
        };
        // A failed spawn drops the revocation, which ends it.
        let spawned = thread::Builder::new()
            .name("ts-pd-revoke".to_owned())
            .spawn(move || revocation.shared.clone().revoke(&mut revocation));
        if let Err(error) = spawned {
            tracing::error!(
                rank = self.engine_rank,
                %error,
                detail = "cannot start revoking unacknowledged KV receives",
                "event=ts_decode_revocation_not_started"
            );
        }
    }

    /// Fence every remote write into the pages published so far: register
    /// the cache under a fresh transfer engine and identity, then deregister
    /// it from the replaced engine, whose keys every published manifest
    /// named. Every receive attached to the replaced transport fails. Once
    /// the deregistration succeeded, the rooms whose manifests named the
    /// replaced engine retire without acknowledgments; if it failed, they
    /// keep waiting for them. Either way it ends `revocation` as it marks
    /// them.
    fn revoke(&self, revocation: &mut Revocation) {
        let fresh = self.transport.fresh_engine().and_then(|engine| {
            crate::new_instance_id()
                .map(|cache_id| (engine, cache_id))
                .map_err(|error| error.to_string())
        });
        let (engine, cache_id) = match fresh {
            Ok(fresh) => fresh,
            Err(error) => {
                // No fence was installed. Dropping `revocation` counts the
                // attempt as a start failure (`Revocation::drop`), so until a
                // later attempt gets further the rank has as little to offer
                // as a transport that cannot fence its writers
                // (`DecodePeer::check_pinned`).
                tracing::error!(
                    rank = self.engine_rank,
                    error,
                    detail = "no fresh transfer engine: the unacknowledged KV receives stay \
                              pinned until a later revocation that starts",
                    "event=ts_decode_revocation_not_started"
                );
                return;
            }
        };
        let (replaced, replaced_cache_id, failed) = {
            let mut state = self.state();
            let attached: Vec<u64> = state
                .targets
                .keys()
                .copied()
                .filter(|&room| {
                    state.tracked.contains(&room)
                        && !matches!(
                            state.rooms.get(room),
                            Some(TransferPoll::Success | TransferPoll::Failed)
                        )
                })
                .collect();
            for &room in &attached {
                state.fail(
                    room,
                    "KV receive revoked: the transfer engine was replaced to fence a \
                     Prefill writer that did not acknowledge a cancellation",
                );
            }
            // New registrations name the fresh engine and identity; no
            // manifest names the replaced engine from here on. The failures
            // that could offer no fence before this belong to earlier
            // attempts; a successful replacement starts the count over.
            let replaced = self.transport.install_engine(engine);
            state.revocation_start_failed = false;
            let replaced_cache_id = std::mem::replace(&mut state.cache_id, cache_id);
            // An unwind after this point must unfence the replaced identity,
            // so record it before anything else runs.
            revocation.replaced_cache_id = Some(replaced_cache_id.clone());
            state.connections.clear();
            // Keep the replaced engines for the peer's lifetime before any
            // later step can unwind: their sessions must not be reused while
            // a Prefill writer may still hold them.
            state.revoked_engines.extend(replaced.iter().cloned());
            (replaced, replaced_cache_id, attached.len())
        };
        if let Some(metrics) = &self.metrics {
            for _ in 0..failed {
                metrics.record_failure();
            }
        }
        let deregistered = self.transport.deregister(&replaced);
        let replaced_sessions: Vec<String> = replaced
            .iter()
            .map(|engine| engine.session_id().to_owned())
            .collect();
        let fresh_session = self.transport.session_id();
        let mut state = self.state();
        // The rooms whose manifests named the replaced engine.
        let named: Vec<u64> = state
            .admissions
            .keys()
            .copied()
            .filter(|room| state.attached_caches.get(room) == Some(&replaced_cache_id))
            .collect();
        match deregistered {
            Ok(()) => {
                tracing::warn!(
                    rank = self.engine_rank,
                    retired_rooms = ?named,
                    failed_attached = failed,
                    ?replaced_sessions,
                    fresh_session,
                    "event=ts_decode_revocation_fenced"
                );
                // Marked under the lock that computed them: a room that
                // retires after this is cleared from `revoked` too.
                state.revoked.extend(named);
                revocation.end(&mut state, None);
            }
            Err(error) => {
                state.unfenced_caches.insert(replaced_cache_id);
                tracing::error!(
                    rank = self.engine_rank,
                    error,
                    pinned_rooms = ?named,
                    failed_attached = failed,
                    ?replaced_sessions,
                    fresh_session,
                    detail = "the replaced engine may still accept writes with its old keys: \
                              these rooms keep waiting for cancellation acknowledgments and \
                              this rank never releases its memory",
                    "event=ts_decode_revocation_unfenced"
                );
                let retry_at = revocation.retry_at;
                revocation.end(&mut state, Some(retry_at));
            }
        }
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
        // Held through the release: a revocation installs its engine under it.
        let state = self.shared.state();
        if state.revoking {
            return Err(
                "cannot release the cache while a revocation replaces its transfer engine"
                    .to_owned(),
            );
        }
        if !state.unfenced_caches.is_empty() {
            tracing::error!(
                rank = self.shared.engine_rank,
                detail = "a revocation could not deregister the cache from the engine it \
                          replaced (see event=ts_decode_revocation_unfenced)",
                "event=ts_decode_release_refused_unfenced"
            );
            return Err(
                "cannot release the cache: a replaced transfer engine kept it registered"
                    .to_owned(),
            );
        }
        let mut receiving: Vec<u64> = state.tracked.iter().copied().collect();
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
        // Checks and replacement share one guard: a room admitted or a
        // revocation started between them would be fenced against an engine
        // that no longer exists.
        let mut state = self.shared.state();
        if state.revoking {
            return Err("cannot restore the cache while a revocation is running".to_owned());
        }
        if !state.tracked.is_empty() {
            return Err("cannot restore the cache while KV receives are in flight".to_owned());
        }
        self.shared.transport.restore_regions(true)?;
        // The wake replaced the engine with one that can fence again: the
        // failures and cooldown before it described the engine the sleep
        // released.
        state.revocation_start_failed = false;
        state.revocation_not_before = None;
        state.cache_id = cache_id;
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
    // A room whose route has not attached has nowhere to send its
    // manifest, so no Prefill rank can reach its pages. Recording the
    // admission anyway would leave a room that no writer serves: it
    // never retires and keeps the cache from being released.
    let targets = state.targets.get(&room).cloned();
    let Some(targets) = targets else {
        tracing::warn!(rid, room, "event=ts_decode_admission_without_route");
        state.fail(
            room,
            "the request reached its remote prefill before its route attached",
        );
        return;
    };
    if state.attached_caches.get(&room) != Some(&state.cache_id) {
        // Defense in depth: `revoke` fails every tracked room with
        // targets before it replaces the cache identity, so a protocol
        // run never reaches here. A room that survived would have its
        // manifest name an engine its writes never registered with.
        tracing::warn!(rid, room, "event=ts_decode_admission_after_cache_replaced");
        state.fail(
            room,
            "the request's route attached under a replaced transfer engine",
        );
        return;
    }
    state.admissions.insert(room, request_pool_index);
    state.waiting_since.insert(room, Instant::now());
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
            // admission and let the usual cancellation fence retire it.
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

/// One request's transfer as the scheduling loop tracks it.
struct Receiver {
    room: u64,
    addr: String,
    started: Instant,
    /// When every Prefill rank's notice had arrived for an announced room:
    /// the admission timeout restarts there.
    noticed: Option<Instant>,
    local: TransferPoll,
    concluded: Option<TransferPoll>,
    draining: Option<Draining>,
}

impl Receiver {
    /// Start the room's drain at `since` unless one already started.
    fn start_drain(&mut self, rid: &str, since: Instant) {
        self.draining.get_or_insert(Draining {
            rid: rid.to_owned(),
            room: self.room,
            since,
        });
    }
}

/// A Decode rank's PD transfer peer.
pub struct DecodePeer {
    shared: Arc<Shared>,
    connect: HashMap<String, mpsc::Sender<(u64, Option<String>)>>,
    stop: Arc<AtomicBool>,
    _heartbeat_stop: mpsc::Sender<()>,
    waiting_timeout: Duration,
    retirement_timeout: Option<Duration>,
    /// Tracked requests, in registration order (every replica member
    /// registers the same requests in the same order).
    order: Vec<String>,
    receivers: HashMap<String, Receiver>,
    /// Active (including draining) rooms owned by `receivers`, maintained only
    /// on the scheduling loop thread for replica-identical admission checks.
    active_rooms: HashMap<u64, String>,
    timeout_logged: bool,
    drain_logged_at: Option<Instant>,
    /// [`DecodeConfig::pinned_timeout`]; zero disables both bounds.
    pinned_timeout: Duration,
    /// When the unreclaimable pages were last reported.
    pinned_logged_at: Option<Instant>,
    /// The pinned-rooms gauge last reported: a round with no draining room
    /// still runs the scan when this is nonzero, to reset it.
    pinned_reported: usize,
    /// When the hung revocation was last reported.
    revocation_logged_at: Option<Instant>,
    /// When the frozen-round diagnostics last ran.
    observed_at: Option<Instant>,
    /// When the failed rooms were last advanced. Retransmission is paced at
    /// one attempt per second, so a polling round need not rescan sooner.
    failed_advanced_at: Option<Instant>,
}

impl DecodePeer {
    /// Start the transfer engine, register the cache, open the status
    /// socket and start the threads.
    pub fn start(config: DecodeConfig) -> Result<(Self, DecodeOutbox), StartError> {
        let layout = Contract::from_wire(&config.layout)?;
        // The pinned bound only makes sense after a revocation had time to
        // start; a transport whose deregistration fences writes relies on it.
        if crate::transport_fences_writes(&config.peer.protocol)
            && !config.pinned_timeout.is_zero()
            && config.pinned_timeout <= config.waiting_timeout
        {
            return Err(StartError::Config(
                "pinned_timeout must exceed waiting_timeout on rdma".to_owned(),
            ));
        }
        let cache_id = crate::new_instance_id().map_err(StartError::CacheIdentity)?;
        let (incoming, messages) = mpsc::channel::<Vec<bytes::Bytes>>();
        let transport = Transport::start(&config.peer, incoming)?;
        let shared = Arc::new(Shared {
            transport,
            state: Mutex::new(State {
                cache_id,
                ..State::default()
            }),
            local_ip: config.peer.local_ip.clone(),
            engine_rank: config.peer.engine_rank,
            engine_rank_label: config.peer.engine_rank.to_string(),
            arena_base: config.arena_base,
            layout_wire: config.layout,
            layout,
            tp_size: config.tp_size,
            tp_rank: config.tp_rank,
            metrics: config.peer.metrics.clone(),
            registration_replied: Condvar::new(),
            next_registration_id: AtomicU64::new(0),
            revocation_finished: Condvar::new(),
        });
        let stop = Arc::new(AtomicBool::new(false));
        {
            let shared = shared.clone();
            let stop = stop.clone();
            thread::Builder::new()
                .name("ts-pd-status".to_owned())
                .spawn(move || loop {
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
                                Ok((room, cache_id, rank)) => {
                                    let ack =
                                        shared.state().acknowledge_cancellation(room, &cache_id, rank);
                                    if let Some(ack) = ack {
                                        log_cancellation_ack(&ack);
                                    }
                                }
                                Err(error) => tracing::error!(%error, "rejecting a malformed cancellation acknowledgment"),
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
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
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
        Ok((
            Self {
                shared,
                connect: HashMap::new(),
                stop,
                _heartbeat_stop: heartbeat_stop,
                waiting_timeout: config.waiting_timeout,
                retirement_timeout: config.retirement_timeout,
                order: Vec::new(),
                receivers: HashMap::new(),
                active_rooms: HashMap::new(),
                timeout_logged: false,
                drain_logged_at: None,
                pinned_timeout: config.pinned_timeout,
                pinned_logged_at: None,
                pinned_reported: 0,
                revocation_logged_at: None,
                observed_at: None,
                failed_advanced_at: None,
            },
            outbox,
        ))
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

    /// A room has waited `pinned_timeout` for an acknowledgment of its
    /// cancellation: on every transport it counts in the pinned-rooms gauge.
    /// While no fence can retire it, in this process its pages cannot be
    /// proven reusable, so the rank also logs it; withdrawing or restarting
    /// the instance is the supervisor's decision, and the gauge is what its
    /// health signal reads.
    ///
    /// The wait is measured per room from the later of its failure, its first
    /// cancellation attempt and its own last acknowledged cancellation
    /// ([`State::last_cancellation_ack`]): the first acknowledgment from each
    /// Prefill target restarts its clock, so a room being worked through a
    /// queue is progress, and a slow queue is no reason to report it. Another
    /// room's traffic is not: the pages stay unreclaimable whether or not the
    /// rest of the rank serves,
    /// so counting them is what makes the condition visible. Failures that
    /// ended without a manifest, or under an engine a successful revocation
    /// replaced, retire locally. A failed revocation records the cache
    /// identity it left registered in `State::unfenced_caches`, so only the
    /// rooms whose manifests named that engine are unfenceable; a revocation
    /// that has run past the pinned budget fences nothing; and one that never
    /// reached a conclusion fences only what an installed fresh engine
    /// covers: if it replaced the cache identity, the identity it replaced is
    /// unfenceable and rooms under the fresh one are not; if it never got
    /// that far, it has no fence for any room. Any of these lands here too.
    ///
    /// Returns the count, for tests and callers without a metrics exporter.
    fn check_pinned(&mut self, now: Instant) -> usize {
        if self.pinned_timeout.is_zero() {
            // The bound is off: report no pinned rooms rather than leaving the
            // series at its last value.
            if let Some(metrics) = &self.shared.metrics {
                metrics.record_pinned_rooms(0, &self.shared.engine_rank_label);
            }
            return 0;
        }
        let log_due = self
            .pinned_logged_at
            .is_none_or(|at| now.saturating_duration_since(at) >= DRAIN_STALL);
        let (unreclaimable_rooms, count, unfenceable) = {
            let state = self.shared.state();
            // A running revocation retires these rooms without their
            // acknowledgments, unless its own native calls never return. The
            // same pinned budget bounds it here and in
            // `check_revocation_hang`, so both reports agree on when the
            // revocation can no longer fence.
            let revocation_hung = state
                .revocation_age(now)
                .is_some_and(|age| age >= self.pinned_timeout);
            // Whether a fence is available to this rank at all. A failed
            // deregistration is per cache identity: it leaves only the rooms
            // whose manifests named that engine unfenceable, while rooms
            // under a later engine can still be retired by a later
            // revocation. This gates the log only: the gauge counts on every
            // transport, and pages become reusable only through
            // `State::revoked`.
            let rank_fences = self.shared.transport.deregistration_fences_writes()
                && !revocation_hung
                && !state.revocation_start_failed;
            let mut unreclaimable_rooms = Vec::new();
            let mut count = 0usize;
            let mut unfenceable = 0usize;
            for receiver in self.receivers.values() {
                let Some(drain) = receiver.draining.as_ref() else {
                    continue;
                };
                let idle_from = state
                    .last_cancellation_ack
                    .get(&drain.room)
                    .copied()
                    .filter(|&at| at > drain.since)
                    .unwrap_or(drain.since);
                if now.saturating_duration_since(idle_from) < self.pinned_timeout
                    || state.cancellation_retired(receiver.room)
                {
                    continue;
                }
                count += 1;
                let fenceable = rank_fences
                    && !awaiting_revocation(&state, drain, now, self.waiting_timeout)
                    // A room with no attached cache never named an engine to
                    // fence, so it is not known fenceable.
                    && state
                        .attached_caches
                        .get(&drain.room)
                        .is_some_and(|cache| !state.unfenced_caches.contains(cache));
                if fenceable {
                    continue;
                }
                unfenceable += 1;
                if log_due && unreclaimable_rooms.len() < 8 {
                    // `idle` is the quantity the bound measures; `since` keeps
                    // the room's whole age available.
                    unreclaimable_rooms.push(format!(
                        "{}(room={}, idle={:.0}s, age={:.0}s)",
                        drain.rid,
                        drain.room,
                        now.saturating_duration_since(idle_from).as_secs_f64(),
                        now.saturating_duration_since(drain.since).as_secs_f64()
                    ));
                }
            }
            (unreclaimable_rooms, count, unfenceable)
        };
        if let Some(metrics) = &self.shared.metrics {
            metrics.record_pinned_rooms(count, &self.shared.engine_rank_label);
        }
        if unfenceable == 0 || !log_due {
            return count;
        }
        self.pinned_logged_at = Some(now);
        tracing::error!(
            rank = self.shared.engine_rank,
            protocol = %self.shared.transport.protocol,
            unreclaimable_rooms = ?unreclaimable_rooms,
            count,
            unreclaimable = unfenceable,
            pinned_timeout_s = self.pinned_timeout.as_secs_f64(),
            "event=ts_decode_pinned_pages"
        );
        count
    }

    /// Whether this rank can never release its cache in this process: a
    /// replaced transfer engine kept it registered after a failed
    /// deregistration, so sleep and weight replacement stay refused for the
    /// rest of the process's life. Reported on every poll, and on
    /// observational rounds at most once a second, independent of the
    /// revocation and pinned bounds and of whether any room is still
    /// draining: a failed deregistration outlives both, and a supervisor must
    /// not lose it when the room-scoped gauges fall back.
    fn report_unreleasable(&self) {
        if let Some(metrics) = &self.shared.metrics {
            let unfenced = !self.shared.state().unfenced_caches.is_empty();
            metrics.record_unreleasable(unfenced, &self.shared.engine_rank_label);
        }
    }

    /// A revocation whose native calls never return fences nothing and holds
    /// the rank out of service: no room connects and the cache is not
    /// released until it ends. It is bounded independently of the rooms still
    /// draining, so a revocation that hangs after its room retired is still
    /// reported. The gauge carries the condition on every round, so a
    /// supervisor can act without parsing logs. Returns whether the bound is
    /// exceeded.
    fn check_revocation_hang(&mut self, now: Instant) -> bool {
        let running_for = {
            let state = self.shared.state();
            if self.pinned_timeout.is_zero() {
                None
            } else {
                state.revocation_age(now)
            }
        };
        let hung = running_for.is_some_and(|running_for| running_for >= self.pinned_timeout);
        if let Some(metrics) = &self.shared.metrics {
            metrics.record_hung_revocation(hung, &self.shared.engine_rank_label);
        }
        if !hung {
            return false;
        }
        let running_for = running_for.expect("hung implies a running revocation");
        if self
            .revocation_logged_at
            .is_none_or(|at| now.saturating_duration_since(at) >= DRAIN_STALL)
        {
            self.revocation_logged_at = Some(now);
            tracing::error!(
                rank = self.shared.engine_rank,
                protocol = %self.shared.transport.protocol,
                elapsed_s = running_for.as_secs_f64(),
                pinned_timeout_s = self.pinned_timeout.as_secs_f64(),
                "event=ts_decode_revocation_hung"
            );
        }
        true
    }

    /// The room- and revocation-scoped diagnostics, for the empty-round path
    /// that already refreshed the unreleasable gauge.
    fn diagnose_rooms(&mut self, now: Instant) {
        self.pinned_reported = self.check_pinned(now);
        self.check_revocation_hang(now);
    }

    /// Advance every failed room: retransmit the cancellation it owes until
    /// its targets acknowledge it (a frozen round skips `poll`, which is where
    /// polling rounds retransmit), and start a fresh drain at the later of the
    /// failure and the first cancellation attempt, so the acknowledgment
    /// window is real and the budget is not reset when the loop resumes.
    fn advance_failed_rooms(&mut self) {
        let failed: Vec<(String, u64, Instant, bool, bool)> = {
            let state = self.shared.state();
            // Rounds with no recorded failure owe no cancellation: skip the
            // receiver scan.
            if state.failed_since.is_empty() {
                return;
            }
            self.receivers
                .iter()
                .filter_map(|(rid, receiver)| {
                    state.failed_since.get(&receiver.room).map(|&since| {
                        (
                            rid.clone(),
                            receiver.room,
                            since,
                            receiver.draining.is_none(),
                            state.cancellation_retired(receiver.room),
                        )
                    })
                })
                .collect()
        };
        for (rid, room, failed_at, missing_drain, retired) in failed {
            // Retransmit until every attached target acknowledges: a room
            // that named no pages may already be retired for page safety and
            // still owe its Prefill ranks a cancellation they never received.
            // `Shared::cancel` paces attempts and skips acknowledged targets.
            self.shared.cancel(room);
            // A retired room owes nothing: the next poll ends it, and a drain
            // started here would only keep the scans running while frozen.
            // Re-check after the send: `cancel` creates the room's
            // cancellation, which retires a room that never admitted pages.
            if missing_drain && !retired && !self.shared.state().cancellation_retired(room) {
                let since = drain_start(&self.shared, room, failed_at);
                if let Some(receiver) = self.receivers.get_mut(&rid) {
                    receiver.start_drain(&rid, since);
                }
            }
        }
    }

    /// The recovery state transition every round runs. A frozen round skips
    /// only the data-plane poll; the cancellations a failed room owes, a due
    /// revocation, and the diagnostics are not skipped, because native writes
    /// and revocation threads do not pause with forward planning.
    fn advance_recovery(&mut self, now: Instant) {
        // A failed room's cancellation is retransmitted at most once per
        // second; polling rounds run far more often than that.
        if self
            .failed_advanced_at
            .is_none_or(|at| now.saturating_duration_since(at) >= CANCEL_RETRY_INTERVAL)
        {
            self.failed_advanced_at = Some(now);
            self.advance_failed_rooms();
        }
        // Only a draining room can owe a revocation or a pinned report: skip
        // the receiver scans when none is, unless the last reported gauge
        // must fall back to zero.
        let draining = self
            .receivers
            .values()
            .any(|receiver| receiver.draining.is_some());
        if draining && self.needs_revocation(now) {
            Shared::start_revocation(&self.shared, now, self.waiting_timeout);
        }
        if draining || self.pinned_reported != 0 {
            self.pinned_reported = self.check_pinned(now);
        }
        // A hung revocation outlives its rooms; report it in every round.
        self.check_revocation_hang(now);
    }

    /// Whether a room has waited the receive budget for its writers to
    /// acknowledge the cancellation while its manifest named the current
    /// transfer engine: only a revocation can retire it now.
    fn needs_revocation(&self, now: Instant) -> bool {
        let state = self.shared.state();
        self.receivers.values().any(|receiver| {
            receiver
                .draining
                .as_ref()
                .is_some_and(|drain| awaiting_revocation(&state, drain, now, self.waiting_timeout))
        })
    }

    fn forget(&mut self, rid: &str) {
        let Some(receiver) = self.receivers.remove(rid) else {
            return;
        };
        self.active_rooms.remove(&receiver.room);
        self.order.retain(|tracked| tracked != rid);
        let mut state = self.shared.state();
        state.clear(receiver.room, &receiver.addr);
        state.rooms_by_rid.remove(rid);
    }
}

impl Drop for DecodePeer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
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

/// Whether `drain` still waits for a revocation that has not started.
fn awaiting_revocation(
    state: &State,
    drain: &Draining,
    now: Instant,
    waiting_timeout: Duration,
) -> bool {
    !state.revoking
        && now.saturating_duration_since(drain.since) >= waiting_timeout
        && !state.cancellation_retired(drain.room)
        && state.admissions.contains_key(&drain.room)
        && state.attached_caches.get(&drain.room) == Some(&state.cache_id)
}

/// When a drain's budget starts: the later of the failure it serves and the
/// room's first cancellation attempt. Later retransmissions do not move it,
/// so an acknowledgment always gets its window.
fn drain_start(shared: &Shared, room: u64, fallback: Instant) -> Instant {
    let state = shared.state();
    let failed = state.failed_since.get(&room).copied().unwrap_or(fallback);
    let sent = state
        .cancellations
        .get(&room)
        .and_then(|cancellation| cancellation.sent)
        .unwrap_or(failed);
    failed.max(sent)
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
        let addr = crate::net::join_host_port(&bootstrap.host, bootstrap.port);
        {
            let mut state = self.shared.state();
            state.tracked.insert(room);
            state.rooms_by_rid.insert(rid.to_owned(), room);
            state.rooms.update(room, TransferPoll::Bootstrapping);
        }
        self.receivers.insert(
            rid.to_owned(),
            Receiver {
                room,
                addr: addr.clone(),
                started: Instant::now(),
                noticed: None,
                local: TransferPoll::Bootstrapping,
                concluded: None,
                draining: None,
            },
        );
        self.order.push(rid.to_owned());
        self.active_rooms.insert(room, rid.to_owned());
        if !self.connect.contains_key(&addr) {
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
        self.connect[&addr]
            .send((room, version))
            .map_err(|_| PdError::Peer("the PD connect thread stopped".to_owned()))
    }

    fn poll(&mut self, mesh: &mut Mesh, replica: &Group) -> Result<Vec<PdEvent>, PdError> {
        let now = Instant::now();
        // A failed deregistration keeps the whole cache unreleasable; report
        // it even when this round returns early on an error.
        self.report_unreleasable();
        if self.order.is_empty() {
            // The unreleasable gauge was just refreshed; only the room- and
            // revocation-scoped checks remain. A hung revocation holds the
            // rank out of service even after every request ended. The pinned
            // check here is defensive: `order` and `receivers` are populated
            // and retired together, and the round that retires the last room
            // already clears the gauge at its tail, so this only guards a
            // stale value.
            self.diagnose_rooms(now);
            self.reap_connect_workers();
            return Ok(Vec::new());
        }
        let mut polls = Vec::with_capacity(self.order.len());
        {
            let mut state = self.shared.state();
            for rid in &self.order {
                let receiver = self.receivers.get_mut(rid).expect("tracked");
                // An announced room is reported connecting until its
                // Prefill ranks' notices arrived; they restart its wait.
                let awaiting_notice = state.awaiting_notice(receiver.room);
                if !awaiting_notice && state.announced.contains(&receiver.room) {
                    receiver.noticed.get_or_insert(now);
                }
                let poll = match receiver.concluded {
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
                            if now.saturating_duration_since(
                                receiver.noticed.unwrap_or(receiver.started),
                            ) >= self.waiting_timeout =>
                        {
                            state.record_failure(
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
                            let waited = state
                                .waiting_since
                                .get(&receiver.room)
                                .map(|since| now.saturating_duration_since(*since));
                            match waited {
                                Some(waited) if waited >= self.waiting_timeout => {
                                    if !self.timeout_logged {
                                        self.timeout_logged = true;
                                        tracing::warn!(
                                            "Some requests never received their KV after \
                                             bootstrapping. Raise \
                                             TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT if a \
                                             longer TTFT is acceptable."
                                        );
                                    }
                                    state.record_failure(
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

        // A failure report, timeout or client abort is not a remote-write
        // fence. Every replica member must cancel every target before the
        // scheduler may recycle any rank's destination pages.
        let mut retired = Vec::with_capacity(self.order.len());
        let mut has_failure = false;
        for (rid, &poll) in self.order.iter().zip(&agreed) {
            let receiver = self.receivers.get_mut(rid).expect("tracked");
            let failed = poll == TransferPoll::Failed as i64;
            if failed {
                has_failure = true;
                receiver.concluded = Some(TransferPoll::Failed);
                self.shared.cancel(receiver.room);
            }
            let safe = !failed || self.shared.state().cancellation_retired(receiver.room);
            // Use the existing replica agreement: one rank timing out must
            // stop every rank before any scheduler recycles these pages.
            let expired = !safe
                && self.retirement_timeout.is_some_and(|timeout| {
                    receiver
                        .draining
                        .as_ref()
                        .is_some_and(|drain| now - drain.since >= timeout)
                });
            retired.push(if expired { -1 } else { i64::from(safe) });
        }
        let retired = if replica.size() > 1 && has_failure {
            mesh.all_reduce(replica, &retired, Reduce::Min)?
        } else {
            retired
        };

        if let Some(index) = retired.iter().position(|&status| status < 0) {
            let rid = &self.order[index];
            tracing::error!(
                rid,
                room = self.receivers[rid].room,
                rank = self.shared.engine_rank,
                "event=ts_decode_retirement_timeout destination pages remain pinned; stopping engine"
            );
            return Err(PdError::Peer(format!(
                "Decode cancellation retirement timed out for request {rid}; \
                 destination pages remain pinned; the engine must be restarted"
            )));
        }

        let mut events = Vec::new();
        let mut ended = Vec::new();
        for ((rid, &poll), &retired) in self.order.iter().zip(&agreed).zip(&retired) {
            let receiver = self.receivers.get_mut(rid).expect("tracked");
            let poll = TransferPoll::from_wire(poll).unwrap_or(TransferPoll::Failed);
            if receiver.local == TransferPoll::Bootstrapping && poll == TransferPoll::Bootstrapped {
                receiver.local = TransferPoll::Bootstrapped;
                events.push(PdEvent::Bootstrapped(rid.clone()));
            } else if poll == TransferPoll::Failed {
                if receiver.local != TransferPoll::Failed {
                    receiver.local = TransferPoll::Failed;
                    // A cancellation, or a failure the status thread recorded
                    // while the loop was paused, may already have timed the
                    // drain; keep that time rather than delaying the clock to
                    // this round.
                    let room = receiver.room;
                    let since = drain_start(&self.shared, room, now);
                    receiver.start_drain(rid, since);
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
                if retired != 0 {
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
                    request_pool_index,
                    kv_ready_at,
                }));
                ended.push(rid.clone());
            }
        }
        for rid in ended {
            self.forget(&rid);
        }
        // The round's replica collectives can block: refresh the clock so the
        // revocation budget and diagnostics see the elapsed time.
        let now = Instant::now();
        // The tail runs the same recovery transition as a frozen round: this
        // round may have ended a room, a revocation may be due, and a
        // revocation thread may have failed meanwhile.
        self.advance_recovery(now);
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
        Ok(events)
    }

    fn observe(&mut self) {
        // The paused loop runs every millisecond; unchanged gauges need no
        // refresh, and a coalesced round still reports within a second.
        let now = Instant::now();
        if self
            .observed_at
            .is_some_and(|at| now.saturating_duration_since(at) < OBSERVE_DIAGNOSTICS)
        {
            return;
        }
        self.observed_at = Some(now);
        // Polling rounds report this at entry; a frozen round has no poll,
        // and the gauge must still advance while the loop is paused.
        self.report_unreleasable();
        self.advance_recovery(now);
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
            receiver.concluded = Some(TransferPoll::Failed);
            // A frozen round runs the same recovery transition, so the drain
            // starts here: a cancellation during a pause is still bounded and
            // reported without waiting for the loop to resume.
            let room = receiver.room;
            self.shared.cancel(room);
            let since = drain_start(&self.shared, room, Instant::now());
            receiver.start_drain(rid, since);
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
    fn a_drain_waits_for_every_attached_target_to_acknowledge() {
        let mut state = State::default();
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Failed);
        state.admissions.insert(1, 3);
        state.cancellations.insert(
            1,
            Cancellation {
                cache_id: "cache".to_owned(),
                ..Cancellation::default()
            },
        );
        // An admission is recorded only with the route its manifest is sent
        // to, and the same lock clears both: a missing target set withholds
        // retirement like any unacknowledged writer instead of releasing
        // pages no local state proves safe.
        assert!(!state.cancellation_retired(1));
        state.targets.insert(
            1,
            Arc::new(vec![Target {
                rank: 0,
                host: "prefill".to_owned(),
                port: 80,
                is_dummy: false,
            }]),
        );
        assert!(!state.cancellation_retired(1));
        state
            .cancellations
            .get_mut(&1)
            .expect("the room's cancellation")
            .acknowledged
            .insert(0);
        assert!(state.cancellation_retired(1));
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
    fn a_revoked_room_retires_without_acknowledgments() {
        let mut state = State::default();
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
        state.cancellations.insert(1, Cancellation::default());
        assert!(!state.cancellation_retired(1));
        state.revoked.insert(1);
        assert!(state.cancellation_retired(1));
        state.clear(1, "prefill:80");
        assert!(state.revoked.is_empty());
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
