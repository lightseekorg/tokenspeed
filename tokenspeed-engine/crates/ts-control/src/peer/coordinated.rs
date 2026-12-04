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

//! V1 control traffic and votes advance from a common replica report on either CPU mesh.
use super::{
    attempt::Attempt,
    offers::{Offers, Vote, CLOSED, DONE, FREEZE, PINNED, READY},
    push::PagePusher,
    read::Reads,
    registered::Replica,
    servicer::empty_event,
    v1::{Closure, Disposition, Generation, Key, Message},
    PeerError, PeerFence, PeerRound, VersionedChannel,
};
use crate::codec::{Reader, Writer};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};
use ts_scheduler::{PeerEventKind, PeerEventView, PeerFetchView, PeerLookupView, Scheduler};

pub(super) struct Report {
    pub now_us: i64,
    retirement_bound_ms: u32,
    quarantine_us: i64,
    can_serve_disk: bool,
    proposals: Vec<(i64, Message, Message)>,
    messages: Vec<(i64, bool, Message)>,
    deadlines: Vec<(u64, i64)>,
    votes: Vec<Vote>,
}
fn write_msg(w: &mut Writer, m: &Message) {
    w.flag(m.reply());
    w.bytes(&m.encode());
}
fn msg(r: &mut Reader<'_>) -> Option<Message> {
    let reply = r.flag()?;
    Message::decode(r.bytes()?, reply)
}
impl Report {
    fn encode(self) -> Vec<u8> {
        let mut w = Writer::new();
        w.i64(self.now_us);
        w.u32(self.retirement_bound_ms);
        w.i64(self.quarantine_us);
        w.flag(self.can_serve_disk);
        w.count(self.proposals.len());
        for (issued_at, q, a) in self.proposals {
            w.i64(issued_at);
            write_msg(&mut w, &q);
            write_msg(&mut w, &a);
        }
        w.count(self.messages.len());
        for (received, economical, m) in self.messages {
            w.i64(received);
            w.flag(economical);
            write_msg(&mut w, &m);
        }
        w.count(self.deadlines.len());
        for (lease, deadline) in self.deadlines {
            w.u64(lease);
            w.i64(deadline);
        }
        w.count(self.votes.len());
        for v in self.votes {
            v.key.put(&mut w);
            w.u64(v.offer);
            w.u8(v.stage);
            w.u8(v.value);
        }
        w.finish()
    }
    fn decode(b: &[u8]) -> Option<Self> {
        let mut r = Reader::new(b);
        let now_us = r.i64()?;
        let retirement_bound_ms = r.u32()?;
        let quarantine_us = r.i64()?;
        let can_serve_disk = r.flag()?;
        let proposals = (0..r.count()?)
            .map(|_| Some((r.i64()?, msg(&mut r)?, msg(&mut r)?)))
            .collect::<Option<Vec<_>>>()?;
        let messages = (0..r.count()?)
            .map(|_| Some((r.i64()?, r.flag()?, msg(&mut r)?)))
            .collect::<Option<Vec<_>>>()?;
        let deadlines = (0..r.count()?)
            .map(|_| Some((r.u64()?, r.i64()?)))
            .collect::<Option<Vec<_>>>()?;
        let votes = (0..r.count()?)
            .map(|_| {
                Some(Vote {
                    key: Key::get(&mut r)?,
                    offer: r.u64()?,
                    stage: r.u8()?,
                    value: r.u8()?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        r.finish(Self {
            now_us,
            retirement_bound_ms,
            quarantine_us,
            can_serve_disk,
            proposals,
            deadlines,
            messages,
            votes,
        })
    }
}

/// Timed-out closes retain only the message, never a lookup, layout or landing.
#[derive(Default)]
struct PendingReleases {
    holders: HashMap<String, HolderReleases>,
}
struct HolderReleases {
    messages: BTreeMap<u64, Message>,
    retry_us: i64,
    last_sent: u64,
}

impl PendingReleases {
    fn insert(&mut self, release: Message, now: i64) {
        let Message::Release(key, _, _) = &release else {
            unreachable!()
        };
        let holder = self.holders.entry(key.holder.name.clone()).or_insert_with(|| {
            tracing::warn!(holder = %key.holder.name, "peer close unconfirmed; pausing new lookups to holder");
            HolderReleases { messages: BTreeMap::new(), last_sent: 0, retry_us: now.saturating_add(1_000_000) }
        });
        holder.messages.insert(key.lease, release);
    }
    fn retry(&mut self, now: i64, outgoing: &mut Vec<Message>) {
        for holder in self.holders.values_mut() {
            if now >= holder.retry_us {
                // Rotate so an unreachable lease cannot monopolize this endpoint.
                use std::ops::Bound::{Excluded, Unbounded};
                let next = holder
                    .messages
                    .range((Excluded(holder.last_sent), Unbounded))
                    .next()
                    .or_else(|| holder.messages.first_key_value());
                if let Some((&id, release)) = next {
                    outgoing.push(release.clone());
                    holder.last_sent = id;
                }
                holder.retry_us = now.saturating_add(if holder.messages.len() == 1 {
                    5_000_000
                } else {
                    100_000
                });
            }
        }
    }
    fn ack(&mut self, key: &Key, offer: u64, disposition: Disposition, closure: Closure) -> bool {
        if closure == Closure::Unknown {
            return false;
        }
        let Some(holder) = self.holders.get_mut(&key.holder.name) else {
            return false;
        };
        if !matches!(holder.messages.get(&key.lease), Some(Message::Release(k, id, d)) if k == key && *id == offer && *d == disposition)
        {
            return false;
        }
        holder.messages.remove(&key.lease);
        if holder.messages.is_empty() {
            self.holders.remove(&key.holder.name);
        }
        true
    }
}

// Leader-only observations. Classify by topology and source tier so a
// cross-node host read cannot set the price of a local device read.
#[derive(Clone, Copy, Default)]
struct ReadCost {
    samples: u32,
    scale: f64,
    next_probe_us: i64,
}
impl ReadCost {
    const BASE_READ_US: f64 = 80_000.0;
    const LOCAL_READ_US_PER_TOKEN: f64 = 15.0;
    const REMOTE_READ_US_PER_TOKEN: f64 = 30.0;
    const PREFILL_US_PER_TOKEN: f64 = 80.0;
    const MARGIN_US: f64 = 20_000.0;
    const PROBE_INTERVAL_US: i64 = 30_000_000;
    const PROBE_COST_FRACTION: f64 = 0.25;

    fn nominal(extra: i32, remote: bool) -> f64 {
        let per_token = if remote {
            Self::REMOTE_READ_US_PER_TOKEN
        } else {
            Self::LOCAL_READ_US_PER_TOKEN
        };
        Self::BASE_READ_US + f64::from(extra) * per_token
    }
    fn observe(&mut self, extra: i32, remote: bool, us: i64) {
        if extra <= 0 || us <= 0 {
            return;
        }
        let scale = (us as f64 / Self::nominal(extra, remote)).clamp(1.0 / 64.0, 64.0);
        self.samples = (self.samples + 1).min(8);
        self.scale += (scale - self.scale) / f64::from(self.samples);
    }
    fn economical(&mut self, extra: i32, remote: bool, now: i64) -> bool {
        if extra <= 0 {
            return false;
        }
        // DP's saved-compute estimate and margin. Use the measured group
        // critical path for the transfer estimate; periodically re-sample.
        let saved = f64::from(extra) * Self::PREFILL_US_PER_TOKEN;
        let nominal = Self::nominal(extra, remote);
        if self.samples == 0 || saved > self.scale * nominal + Self::MARGIN_US {
            return true;
        }
        if now >= self.next_probe_us
            && saved > nominal * Self::PROBE_COST_FRACTION + Self::MARGIN_US
        {
            self.next_probe_us = now.saturating_add(Self::PROBE_INTERVAL_US);
            return true;
        }
        false
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ReadPath {
    bucket: usize,
    remote: bool,
}

impl ReadPath {
    pub(super) fn from_tiers(
        key: &Key,
        width: usize,
        mut tiers: impl Iterator<Item = ts_scheduler::PeerTier>,
    ) -> Option<Self> {
        use ts_scheduler::PeerTier;
        let mask = tiers.try_fold(0, |mask, tier| {
            Some(
                mask | match tier {
                    PeerTier::Device => 1,
                    PeerTier::Host => 2,
                    PeerTier::Disk => 4,
                    _ => return None,
                },
            )
        })?;
        let remote = key.reader.name.rsplit_once(':').map(|p| p.0)
            != key.holder.name.rsplit_once(':').map(|p| p.0);
        (mask != 0).then_some(Self {
            bucket: usize::from(remote) * 16 + usize::from(width == 8) * 8 + mask,
            remote,
        })
    }
}

pub(super) struct Control {
    costs: [ReadCost; 32],
    origin: Instant,
    deadlines: Vec<(u64, i64)>,
    pub layout: Arc<Replica>,
    rank: usize,
    gen: Generation,
    ch: Option<VersionedChannel>,
    known: HashMap<String, (Generation, Arc<Replica>)>,
    rediscover: HashSet<String>,
    attempts: BTreeMap<u64, Attempt>,
    offers: Offers,
    pusher: Arc<dyn PagePusher>,
    pending_releases: PendingReleases,
    cap_warn_after_us: i64,
    votes: Vec<Vote>,
    proposals: Vec<(i64, Message, Message)>,
    fences: VecDeque<Vec<u64>>,
    signaled: mpsc::Receiver<Instant>,
    missing: Vec<PeerEventView>,
    pub(super) async_host: bool,
    admission: bool,
    pub(super) require_retirement: bool,
    replica_can_serve_disk: bool,
    retirement_bound_ms: u32,
    quarantine_us: i64,
    push_timeout: Duration,
    pub meter: Option<Arc<ts_metrics::PeerMetrics>>,
    pub logical_meter: Option<Arc<ts_metrics::PeerMetrics>>,
}
impl Control {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        origin: Instant,
        layout: Arc<Replica>,
        rank: usize,
        gen: Generation,
        ch: Option<VersionedChannel>,
        device_pin_gate: Arc<super::servicer::DevicePinGate>,
        pusher: Arc<dyn PagePusher>,
        retirement_bound_ms: u32,
        quarantine_us: i64,
        push_timeout: Duration,
    ) -> (Self, PeerFence) {
        let replica_can_serve_disk = layout.can_push_disk();
        let (tx, signaled) = mpsc::channel();
        (
            Self {
                costs: [ReadCost::default(); 32],
                origin,
                deadlines: Vec::new(),
                layout,
                rank,
                gen,
                ch,
                known: HashMap::new(),
                rediscover: HashSet::new(),
                attempts: BTreeMap::new(),
                offers: Offers::new(device_pin_gate),
                pusher,
                pending_releases: PendingReleases::default(),
                cap_warn_after_us: 0,
                votes: Vec::new(),
                proposals: Vec::new(),
                fences: VecDeque::new(),
                signaled,
                missing: Vec::new(),
                async_host: false,
                admission: true,
                require_retirement: false,
                replica_can_serve_disk,
                retirement_bound_ms,
                quarantine_us: quarantine_us.max(0),
                push_timeout,
                meter: None,
                logical_meter: None,
            },
            PeerFence(tx),
        )
    }
    pub fn reader(&self) -> bool {
        self.layout.accepts_reads
    }
    pub fn wake(&self) -> Option<Arc<super::DriverWake>> {
        self.ch.as_ref().map(|c| c.versioned_wake.clone())
    }
    pub fn has_work(&self) -> bool {
        self.len() != 0
            || !self.pending_releases.holders.is_empty()
            || !self.votes.is_empty()
            || !self.proposals.is_empty()
            || self.ch.as_ref().is_some_and(|c| !c.inbox.lock().is_empty())
    }
    pub fn len(&self) -> usize {
        self.attempts.len() + self.offers.active_count()
    }
    pub fn cancel_request(&mut self, rid: &str) {
        for attempt in self
            .attempts
            .values_mut()
            .filter(|a| a.lookup.request_id == rid)
        {
            attempt.invalidate();
        }
    }
    pub fn invalidate(&mut self) {
        if self.admission {
            tracing::warn!(
                "weight generation changed; restart to resume cross-layout peer sharing"
            );
        }
        self.pause_admission();
    }
    pub fn pause_admission(&mut self) {
        self.admission = false;
        self.known.clear();
        self.rediscover.clear();
        for a in self.attempts.values_mut() {
            a.invalidate();
        }
    }
    pub fn install_layout(&mut self, layout: Arc<Replica>) {
        assert!(!self.admission && self.len() == 0);
        self.gen.epoch = self
            .gen
            .epoch
            .checked_add(1)
            .expect("peer generation exhausted");
        self.replica_can_serve_disk = layout.can_push_disk();
        self.layout = layout;
        self.known.clear();
        self.rediscover.clear();
    }

    pub fn resume_admission(&mut self) -> (Generation, Arc<Replica>) {
        self.admission = true;
        (self.gen.clone(), self.layout.clone())
    }

    fn send(&self, m: Message) {
        let Some(ch) = &self.ch else {
            return;
        };
        let to = match &m {
            Message::LayoutReq(..) | Message::LayoutReply(..) => return,
            Message::Lookup(k, ..) | Message::Pin(k, ..) | Message::Release(k, ..) => {
                &k.holder.name
            }
            Message::Expired(k, _)
            | Message::Offered(k, ..)
            | Message::Grant(k, ..)
            | Message::Ack(k, ..) => &k.reader.name,
        };
        if let Err(e) = ch.net.versioned(to, &m) {
            tracing::warn!(%e,to,"v1 peer message not queued");
        }
    }
    pub fn dispatch(
        &mut self,
        fetches: Vec<PeerFetchView>,
        lookups: Vec<PeerLookupView>,
        now: i64,
    ) {
        if !fetches.is_empty() {
            self.fences
                .push_back(fetches.iter().map(|f| f.lease.id).collect());
        }
        for f in fetches {
            let failed = PeerEventView {
                kind: PeerEventKind::FetchDone,
                request_id: f.request_id.clone(),
                lease: f.lease.clone(),
                ..empty_event()
            };
            if self.admission {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    self.attempts.entry(f.lease.id)
                {
                    if let Some(mut a) = self
                        .known
                        .get(&f.holder)
                        .and_then(|source| Attempt::restore(&f, &self.gen, source))
                    {
                        a.require_retirement = self.require_retirement;
                        entry.insert(a);
                    }
                }
            }
            if let Some(v) = self
                .attempts
                .get_mut(&f.lease.id)
                .and_then(|a| a.reserve(f, &self.layout, self.rank, now))
            {
                self.votes.push(v);
            } else {
                self.missing.push(failed);
            }
        }
        for mut q in lookups {
            let id = q.lease.id;
            let suppressed =
                !self.admission || self.pending_releases.holders.contains_key(&q.holder);
            if suppressed || self.attempts.len() >= 4096 {
                if !suppressed && self.rank == 0 && now >= self.cap_warn_after_us {
                    tracing::warn!("peer attempt limit reached; falling back to local prefill");
                    self.cap_warn_after_us = now.saturating_add(60_000_000);
                }
                self.missing.push(super::autonomous::fallback(q.lease));
                continue;
            }
            if self.rank == 0 {
                let budget = q.deadline_us.saturating_sub(now).max(0);
                q.deadline_us = (self.origin.elapsed().as_micros() as i64).saturating_add(budget);
                tracing::debug!(
                    lease = id,
                    sent_us = q.deadline_us - budget,
                    deadline_us = q.deadline_us,
                    "sharded peer lookup dispatched"
                );
                self.deadlines.push((id, q.deadline_us));
            }
            let target = q.holder.clone();
            let mut a = Attempt::new(q);
            a.require_retirement = self.require_retirement;
            if let Some((g, source)) = self
                .known
                .get(&target)
                .filter(|_| !self.rediscover.contains(&target))
            {
                if let Some(m) = a.query(&self.gen, &self.layout, g, source.clone()) {
                    self.send(m);
                }
            } else if let Some(ch) = &self.ch {
                let _ = ch
                    .net
                    .versioned(&target, &Message::LayoutReq(id, self.gen.name.clone()));
            }
            self.attempts.insert(id, a);
        }
    }
    pub fn report(&mut self) -> Vec<u8> {
        let inbox = self
            .ch
            .as_ref()
            .map(|c| std::mem::take(&mut *c.inbox.lock()))
            .unwrap_or_default();
        let messages = inbox
            .into_iter()
            .map(|(at, m)| {
                let received = at.saturating_duration_since(self.origin).as_micros() as i64;
                let mut economical = true;
                if let Message::Offered(k, Some((o, _, pages))) = &m {
                    if let Some(a) = self
                        .attempts
                        .get(&k.lease)
                        .filter(|a| a.awaiting_answer(k, received))
                    {
                        let extra = o.end.saturating_sub(a.lookup.local_tokens);
                        let path = a.estimated_read_path(k, &self.layout, o.end, pages);
                        economical = path.is_some_and(|p| {
                            self.costs[p.bucket].economical(extra, p.remote, received)
                        });
                        tracing::debug!(
                            lease = k.lease,
                            extra,
                            ?path,
                            economical,
                            "sharded peer group choice"
                        );
                    }
                }
                (received, economical, m)
            })
            .collect();
        Report {
            now_us: self.origin.elapsed().as_micros() as i64,
            retirement_bound_ms: self.retirement_bound_ms,
            quarantine_us: self.quarantine_us,
            can_serve_disk: self.pusher.can_serve_disk(),
            messages,
            votes: std::mem::take(&mut self.votes),
            deadlines: std::mem::take(&mut self.deadlines),
            proposals: std::mem::take(&mut self.proposals),
        }
        .encode()
    }
    pub fn unpack(reports: &[Vec<u8>]) -> Result<Vec<Report>, PeerError> {
        reports
            .iter()
            .map(|b| Report::decode(b).ok_or(PeerError::Report))
            .collect()
    }
    fn receive(
        &mut self,
        received: i64,
        economical: bool,
        m: Message,
        s: &mut Scheduler,
        round: &mut PeerRound,
    ) {
        let now = round.now_us;
        match &m {
            Message::LayoutReply(id, g, sid, d, wire) => {
                if !self.admission
                    || self
                        .attempts
                        .get(id)
                        .is_none_or(|a| a.lookup.holder != g.name)
                {
                    return;
                }
                if *sid != self.layout.semantic {
                    if let Some(attempt) = self.attempts.get_mut(id) {
                        attempt.reject_discovery(round);
                    }
                    return;
                }
                let Some(source) = Replica::decode(*sid, wire.clone()) else {
                    return;
                };
                if *d != source.digest {
                    return;
                }
                let source = Arc::new(source);
                self.rediscover.remove(&g.name);
                self.known
                    .insert(g.name.clone(), (g.clone(), source.clone()));
                if let Some(q) = self
                    .attempts
                    .get_mut(id)
                    .and_then(|a| a.query(&self.gen, &self.layout, g, source))
                {
                    self.send(q);
                }
            }
            Message::Lookup(k, ..) if self.rank == 0 => {
                let previous = self.offers.offer_id(k);
                let reply = if self.admission {
                    self.offers.lookup(
                        k,
                        &self.gen,
                        &self.layout,
                        self.replica_can_serve_disk,
                        &m,
                        s,
                        self.pusher.as_ref(),
                        now,
                    )
                } else {
                    Message::Offered(k.clone(), None)
                };
                if matches!(&reply, Message::Offered(_, Some((o, _, _))) if Some(o.id) != previous)
                {
                    self.proposals.push((now, m.clone(), reply.clone()));
                }
                self.send(reply);
            }
            Message::Offered(k, offer) => {
                // A restarted holder can only reject a lookup carrying its old
                // generation. Rediscover after a miss, without evicting a newer layout.
                if offer.is_none()
                    && self
                        .attempts
                        .get(&k.lease)
                        .is_some_and(|a| a.awaiting_answer(k, received))
                    && self
                        .known
                        .get(&k.holder.name)
                        .is_some_and(|(g, _)| g == &k.holder)
                {
                    self.rediscover.insert(k.holder.name.clone());
                }
                if let Some(a) = self.attempts.get_mut(&k.lease) {
                    if let Some(pin) = a.renewed_offer(&m, now) {
                        self.send(pin);
                        return;
                    }
                    let count = round.events.len();
                    let decisions = round.decisions.len();
                    a.answer(&m, received, economical, round);
                    if self.rank == 0 && round.decisions.len() != decisions {
                        if let Some(meter) = &self.meter {
                            meter.decision(
                                round
                                    .decisions
                                    .last()
                                    .expect("an answer recorded a decision")
                                    .1,
                            );
                        }
                    }
                    tracing::debug!(
                        rank = self.rank,
                        lease = k.lease,
                        received_us = received,
                        advanced_us = now,
                        tokens = round.events.get(count).map(|event| event.num_tokens),
                        "sharded peer lookup reply"
                    );
                }
            }
            Message::Pin(k, o) => {
                if !self.admission || k.holder != self.gen {
                    self.send(Message::Grant(k.clone(), o.clone(), false));
                    return;
                }
                let (reply, v) = self.offers.pin(
                    k,
                    o,
                    s,
                    self.pusher.as_ref(),
                    self.replica_can_serve_disk,
                    now,
                );
                if let Some(v) = v {
                    self.votes.push(v);
                }
                if let Some(r) = reply {
                    self.send(r);
                }
            }
            Message::Expired(k, o) => {
                if let Some(q) = self
                    .attempts
                    .get_mut(&k.lease)
                    .and_then(|a| a.expired(k, o, &self.layout, now))
                {
                    self.send(q);
                }
            }
            Message::Grant(k, o, ok) => {
                if !*ok
                    && self
                        .known
                        .get(&k.holder.name)
                        .is_some_and(|(g, _)| g == &k.holder)
                {
                    self.rediscover.insert(k.holder.name.clone());
                }
                if let Some(r) = self
                    .attempts
                    .get_mut(&k.lease)
                    .and_then(|a| a.grant(k, o, *ok, now))
                {
                    self.send(r);
                }
            }
            Message::Release(k, id, d) => {
                if k.holder != self.gen {
                    self.send(Message::Ack(k.clone(), *id, *d, Closure::Stale));
                    return;
                }
                let (reply, v) = self.offers.close(k, *id, *d, self.pusher.as_ref(), now);
                if let Some(v) = v {
                    self.votes.push(v);
                }
                if let Some(r) = reply {
                    self.send(r);
                }
            }
            Message::Ack(k, id, d, c) => {
                if let Some(a) = self.attempts.get_mut(&k.lease) {
                    a.ack(k, *id, *d, *c, round);
                } else if self.pending_releases.ack(k, *id, *d, *c)
                    && *c == Closure::Stale
                    && self
                        .known
                        .get(&k.holder.name)
                        .is_some_and(|(g, _)| g == &k.holder)
                {
                    self.rediscover.insert(k.holder.name.clone());
                }
            }
            _ => (),
        }
    }
    pub fn advance(
        &mut self,
        mut reports: Vec<Report>,
        s: &mut Scheduler,
        reads: Option<&Reads>,
        round: &mut PeerRound,
    ) -> Result<(), PeerError> {
        if reports.len() != self.layout.members.len() {
            return Err(PeerError::Report);
        }
        let all_can_serve_disk = reports.iter().all(|r| r.can_serve_disk);
        if self.layout.can_push_disk()
            && self.replica_can_serve_disk
            && !all_can_serve_disk
            && self.rank == 0
        {
            tracing::error!(
                holder = %self.gen.name,
                "holder member disabled Disk push serving; truncating future peer offers to Device/Host"
            );
        }
        self.replica_can_serve_disk = all_can_serve_disk;
        if let Some(meter) = &self.logical_meter {
            if self.rank == 0 {
                meter.snapshot(
                    "disk_push_quarantined",
                    usize::from(self.layout.can_push_disk() && !all_can_serve_disk),
                );
            }
        }
        let first = &mut reports[0];
        let retirement_bound_ms = first.retirement_bound_ms;
        let quarantine_us = first.quarantine_us.max(0);
        // Coordinated rounds share rank zero's reported clock. Use it for both
        // proposal timestamps and expiry, even if member process origins differ.
        let now = round.now_us;
        for (issued_at, q, a) in first.proposals.drain(..) {
            if self.rank == 0 {
                continue;
            }
            self.offers.install(
                &q,
                &a,
                self.layout.contract.plan.prefix_granularity,
                self.layout.members.len(),
                issued_at,
            );
        }
        for (lease, deadline) in first.deadlines.drain(..) {
            if let Some(a) = self.attempts.get_mut(&lease) {
                a.set_lookup_deadline(deadline);
            }
        }
        for (received, economical, m) in first.messages.drain(..) {
            self.receive(received, economical, m, s, round);
        }
        for (i, r) in reports.iter().enumerate() {
            for v in &r.votes {
                let reply = match v.stage {
                    PINNED | CLOSED => self.offers.vote(i, v, s, now),
                    READY | DONE | FREEZE => self
                        .attempts
                        .get_mut(&v.key.lease)
                        .and_then(|a| a.vote(i, v, quarantine_us, now, round)),
                    _ => return Err(PeerError::Report),
                };
                if let Some(m) = reply {
                    if let Message::Grant(key, offer, false) = &m {
                        // Consensus refused this offer. No reader could have
                        // obtained GO, so each holder can roll back its own ticket
                        // even if the reader disappeared before sending RELEASE.
                        let (_, vote) = self.offers.close(
                            key,
                            offer.id,
                            Disposition::Abort,
                            self.pusher.as_ref(),
                            now,
                        );
                        self.votes.extend(vote);
                    }
                    self.send(m);
                }
            }
        }
        while !self.fences.is_empty() && self.signaled.try_recv().is_ok() {
            for id in self.fences.pop_front().unwrap() {
                if let Some(a) = self.attempts.get_mut(&id) {
                    a.fence();
                }
            }
        }
        let mut outgoing = Vec::new();
        for a in self.attempts.values_mut() {
            if self.async_host {
                if let Some(v) = a.reserve_host(s, &self.layout, now, round)? {
                    self.votes.push(v);
                }
            }
            let (v, m) = a.tick(
                self.retirement_bound_ms,
                reads,
                self.meter.as_ref().map(|m| (m, self.rank)),
                self.push_timeout,
                now,
                round,
            );
            if self.rank == 0 {
                if let Some((path, extra, elapsed, hit)) = a.take_read_sample(now) {
                    let measured = if hit {
                        elapsed
                    } else {
                        elapsed.max(i64::from(extra) * ReadCost::PREFILL_US_PER_TOKEN as i64)
                    };
                    self.costs[path.bucket].observe(extra, path.remote, measured);
                    tracing::debug!(
                        lease = a.lookup.lease.id,
                        ?path,
                        extra,
                        elapsed,
                        hit,
                        "sharded peer read outcome"
                    );
                }
            }
            if let Some(v) = v {
                self.votes.push(v);
            }
            if let Some(m) = m {
                outgoing.push(m);
            }
        }
        self.attempts.retain(|_, attempt| {
            if let Some(release) = attempt.take_pending_release(now) {
                self.pending_releases.insert(release, now);
            }
            !attempt.finished()
        });
        self.pending_releases.retry(now, &mut outgoing);
        for m in outgoing {
            self.send(m);
        }
        let expired = self.offers.expire(
            now,
            if self.require_retirement {
                0
            } else {
                retirement_bound_ms
            },
            s,
            self.pusher.as_ref(),
        );
        self.votes.extend(expired);
        round.events.append(&mut self.missing);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_cost_uses_incremental_tokens_and_periodically_rechecks_a_slow_path() {
        let mut cost = ReadCost::default();
        assert!(!cost.economical(0, true, 1));
        assert!(cost.economical(1280, true, 1));
        cost.observe(1280, true, 72_000);
        assert!(cost.economical(1280, true, 2));
        assert!(!cost.economical(128, true, 2));
        let mut slow = ReadCost::default();
        slow.observe(8192, true, 2_000_000);
        assert!(slow.economical(8192, true, 1));
        assert!(!slow.economical(8192, true, 2));
        assert!(slow.economical(8192, true, 30_000_001));
    }

    #[test]
    fn late_releases_retry_fairly_and_only_matching_terminal_acks_unblock_a_holder() {
        let generation = |name: &str| Generation {
            name: name.into(),
            incarnation: 1,
            epoch: 1,
        };
        let key = Key {
            reader: generation("reader"),
            holder: generation("offline"),
            lease: 1,
        };
        let second = Key {
            lease: 2,
            ..key.clone()
        };
        let disposition = Disposition::Abort;
        let first_release = Message::Release(key.clone(), 11, disposition);
        let second_release = Message::Release(second.clone(), 12, disposition);
        let mut pending = PendingReleases::default();
        pending.insert(first_release.clone(), 0);
        pending.insert(second_release.clone(), 0);
        assert!(!pending.holders.contains_key("healthy"));
        let mut out = Vec::new();
        for now in [0, 1_000_000, 1_000_001, 1_100_000, 1_200_000] {
            pending.retry(now, &mut out);
        }
        assert_eq!(
            out,
            vec![first_release.clone(), second_release, first_release]
        );
        assert!(!pending.ack(&key, 12, disposition, Closure::Closed));
        assert!(!pending.ack(&key, 11, disposition, Closure::Unknown));
        assert!(!pending.ack(&key, 11, Disposition::Complete, Closure::Closed));
        let mut stale_key = key.clone();
        stale_key.holder.epoch += 1;
        assert!(!pending.ack(&stale_key, 11, disposition, Closure::Closed));
        assert!(pending.ack(&second, 12, disposition, Closure::Stale));
        assert!(pending.holders.contains_key("offline"));
        assert!(pending.ack(&key, 11, disposition, Closure::Closed));
        assert!(pending.holders.is_empty());
    }
}

#[cfg(test)]
#[path = "forward_test.rs"]
mod forward_test;
