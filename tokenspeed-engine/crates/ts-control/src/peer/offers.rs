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

//! Per-member exact pin and close votes for versioned source offers.
use super::{
    push::PagePusher,
    registered::Replica,
    v1::{
        put_pages, Closure, Digest, Disposition, Generation, Key, Message, Offer, MAX_MANIFEST_ROWS,
    },
};
use crate::codec::Writer;
use sha2::{Digest as _, Sha256};
use std::collections::HashMap;
use std::sync::Arc;
use ts_scheduler::{
    PeerAnswerView, PeerEventView, PeerLeaseView, PeerPageView, PeerTier, Scheduler,
};

/// One vote from a member; the reporting rank comes from the collective.
#[derive(Clone)]
pub(super) struct Vote {
    pub key: Key,
    pub offer: u64,
    pub stage: u8,
    pub value: u8,
}
pub(super) const PINNED: u8 = 1;
pub(super) const CLOSED: u8 = 2;
pub(super) const READY: u8 = 3;
pub(super) const DONE: u8 = 4;
pub(super) const FREEZE: u8 = 5;

pub(super) fn manifest(pages: &[PeerPageView]) -> Digest {
    let mut sorted = pages.to_vec();
    sorted.sort_by_key(|p| (p.group_id, p.slot));
    let mut w = Writer::new();
    w.u8(1);
    put_pages(&mut w, &sorted);
    Sha256::digest(w.finish()).into()
}
pub(super) fn prefix(tokens: &[i32]) -> Digest {
    let mut w = Writer::new();
    w.u8(1);
    w.i32s(tokens);
    Sha256::digest(w.finish()).into()
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum Phase {
    Soft,
    Preparing,
    Granted,
    Closing(Disposition),
    Closed(Disposition),
}

impl Phase {
    fn cleanup(
        self,
        now: i64,
        until: i64,
        retirement_bound_ms: u32,
        votes: &[Option<u8>],
    ) -> Option<Disposition> {
        match self {
            Self::Preparing if now >= until => Some(Disposition::Abort),
            Self::Granted
                if retirement_bound_ms > 0
                    && now >= until.saturating_add(i64::from(retirement_bound_ms) * 1_000) =>
            {
                Some(Disposition::Abort)
            }
            Self::Closing(d)
                if now >= until
                    && votes.iter().all(Option::is_some)
                    && votes.contains(&Some(0)) =>
            {
                Some(d)
            }
            _ => None,
        }
    }
}

struct Record {
    offer: Offer,
    query: Digest,
    checkpoint: PeerEventView,
    prefix: Digest,
    phase: Phase,
    held: bool,
    unpin_retry_us: i64,
    votes: Vec<Option<u8>>,
    until: i64,
}
pub(super) struct Offers {
    device_pin_gate: Arc<super::servicer::DevicePinGate>,
    next: u64,
    records: HashMap<Key, Record>,
}

fn try_release_pin(
    r: &mut Record,
    now: i64,
    mut close_pin: impl FnMut(&PeerLeaseView, i64) -> Result<bool, String>,
) -> bool {
    if !r.held {
        return true;
    }
    match close_pin(&r.checkpoint.lease, now) {
        Ok(true) => {
            r.held = false;
            true
        }
        Ok(false) => {
            tracing::error!(
                lease = r.checkpoint.lease.id,
                reader = %r.checkpoint.lease.reader,
                offer = r.offer.id,
                "close_peer_offer returned false after unanimous drain; retaining pin for retry"
            );
            false
        }
        Err(error) => {
            tracing::error!(
                %error,
                lease = r.checkpoint.lease.id,
                reader = %r.checkpoint.lease.reader,
                offer = r.offer.id,
                "close_peer_offer failed after unanimous drain; retaining pin for retry"
            );
            false
        }
    }
}

impl Offers {
    pub fn new(device_pin_gate: Arc<super::servicer::DevicePinGate>) -> Self {
        Self {
            device_pin_gate,
            next: 1,
            records: HashMap::new(),
        }
    }
    pub fn active_count(&self) -> usize {
        self.records
            .values()
            .filter(|r| !matches!(r.phase, Phase::Soft | Phase::Closed(_)) || r.held)
            .count()
    }
    pub fn offer_id(&self, key: &Key) -> Option<u64> {
        self.records.get(key).map(|r| r.offer.id)
    }
    pub fn expire(
        &mut self,
        now: i64,
        retirement_bound_ms: u32,
        s: &mut Scheduler,
        pusher: &dyn PagePusher,
    ) -> Vec<Vote> {
        self.expire_with(now, retirement_bound_ms, pusher, |lease, t| {
            s.close_peer_offer(lease, t).map_err(|e| e.to_string())
        })
    }

    fn expire_with(
        &mut self,
        now: i64,
        retirement_bound_ms: u32,
        pusher: &dyn PagePusher,
        mut close_pin: impl FnMut(&PeerLeaseView, i64) -> Result<bool, String>,
    ) -> Vec<Vote> {
        for r in self.records.values_mut() {
            if matches!(r.phase, Phase::Closed(_))
                && r.held
                && now >= r.unpin_retry_us
                && !try_release_pin(r, now, &mut close_pin)
            {
                r.unpin_retry_us = now.saturating_add(1_000_000);
            }
        }
        let due: Vec<_> = self
            .records
            .iter()
            .filter_map(|(k, r)| {
                let disposition = r
                    .phase
                    .cleanup(now, r.until, retirement_bound_ms, &r.votes)?;
                Some((k.clone(), r.offer.id, disposition))
            })
            .collect();
        let mut votes = Vec::new();
        for (key, id, d) in due {
            let (_, vote) = self.close(&key, id, d, pusher, now);
            votes.extend(vote);
        }
        self.records.retain(|_, r| {
            !matches!(r.phase, Phase::Soft | Phase::Closed(_)) || r.held || r.until > now
        });
        votes
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup(
        &mut self,
        key: &Key,
        local: &Generation,
        layout: &Replica,
        replica_can_serve_disk: bool,
        msg: &Message,
        scheduler: &mut Scheduler,
        pusher: &dyn PagePusher,
        now: i64,
    ) -> Message {
        let can_push_disk =
            layout.can_push_disk() && replica_can_serve_disk && pusher.can_serve_disk();
        self.lookup_with(
            key,
            local,
            layout,
            can_push_disk,
            msg,
            now,
            |candidate, include_disk| {
                if include_disk {
                    scheduler.answer_peer_lookup_bounded(candidate, 0)
                } else {
                    scheduler.answer_peer_lookup_without_disk(candidate, 0)
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup_with(
        &mut self,
        key: &Key,
        local: &Generation,
        layout: &Replica,
        can_push_disk: bool,
        msg: &Message,
        now: i64,
        mut query_answer: impl FnMut(&PeerEventView, bool) -> PeerAnswerView,
    ) -> Message {
        let Message::Lookup(_, s, _, l, p) = msg else {
            unreachable!()
        };
        let miss = || Message::Offered(key.clone(), None);
        if key.holder != *local || *s != layout.semantic || *l != layout.digest {
            return miss();
        }
        let hash: Digest = Sha256::digest(msg.encode()).into();
        // Expiration may run after this round's messages. Replace only unpinned
        // metadata (including soft offers whose Device pages became gated by a
        // newly recorded `pages_to_copy`); a new lookup always gets a fresh
        // holder-issued capability.
        if self.records.get(key).is_some_and(|r| {
            r.phase == Phase::Soft
                && (r.until <= now
                    || (r.query == hash && !self.device_pin_gate.allows(&r.checkpoint.pages)))
        }) {
            self.records.remove(key);
        }
        if let Some(r) = self.records.get(key) {
            if r.query != hash
                || r.phase != Phase::Soft
                || r.until <= now
                || (!can_push_disk && r.checkpoint.pages.iter().any(|p| p.tier == PeerTier::Disk))
                || !self.device_pin_gate.allows(&r.checkpoint.pages)
            {
                return miss();
            }
            return Message::Offered(
                key.clone(),
                Some((r.offer.clone(), r.prefix, r.checkpoint.pages.clone())),
            );
        }
        if self.records.len() >= 4096 {
            return miss();
        }
        let lease = PeerLeaseView {
            reader: key.reader.name.clone(),
            id: key.lease,
        };
        let mut event = p.lookup_event(&lease);
        // Soft offers reserve no source pages. PIN rechecks capacity and the exact manifest.
        // If this holder cannot serve Disk pushes (no staging ring / disk bounds /
        // quarantined push endpoint on any replica member), truncate cleanly to
        // its Device/Host prefix instead of returning a full miss.
        let mut answer = query_answer(&event, can_push_disk);
        let grain = layout.contract.plan.prefix_granularity as i32;
        if (answer.pages.len() > MAX_MANIFEST_ROWS || !self.device_pin_gate.allows(&answer.pages))
            && grain > 0
            && answer.num_tokens >= grain
        {
            // Cap the offered checkpoint to the longest valid prefix whose
            // manifest fits within MAX_MANIFEST_ROWS and whose Device pages are
            // all allowed by `device_pin_gate`, so the encoded Offer always
            // round-trips cleanly and an immediate reader PIN never fails
            // `Grant(false)` on an unconfirmed `pages_to_copy` destination.
            let mut best = None;
            let mut lo = 1i32;
            let mut hi = if answer.num_tokens % grain != 0 {
                answer.num_tokens / grain
            } else {
                (answer.num_tokens / grain).saturating_sub(1)
            };
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let bound = mid.saturating_mul(grain);
                let hashes = bound as usize / grain as usize;
                if hashes > event.prefix_hashes.len() || bound as usize > event.tokens.len() {
                    hi = mid - 1;
                    continue;
                }
                let probe = PeerEventView {
                    kind: event.kind,
                    lease: event.lease.clone(),
                    request_id: event.request_id.clone(),
                    prefix_hashes: event.prefix_hashes[..hashes].to_vec(),
                    tokens: event.tokens[..bound as usize].to_vec(),
                    max_tokens: bound,
                    num_tokens: 0,
                    pages: Vec::new(),
                    demote: false,
                    checkpoint: event.checkpoint.clone(),
                };
                let candidate = query_answer(&probe, can_push_disk);
                if candidate.pages.len() <= MAX_MANIFEST_ROWS
                    && self.device_pin_gate.allows(&candidate.pages)
                {
                    if candidate.num_tokens > 0 && !candidate.pages.is_empty() {
                        best = Some(candidate);
                    }
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            match best {
                Some(capped) => answer = capped,
                None => return miss(),
            }
        }
        let end = answer.num_tokens;
        if end <= 0
            || end > p.max_tokens
            || end as usize > p.tokens.len()
            || answer.pages.is_empty()
            || answer.pages.len() > MAX_MANIFEST_ROWS
            || !self.device_pin_gate.allows(&answer.pages)
            || answer.pages.iter().any(|page| match page.tier {
                PeerTier::Device | PeerTier::Host => false,
                PeerTier::Disk => {
                    !can_push_disk
                        || layout
                            .members
                            .first()
                            .and_then(|m| m.disk_bounds.get(page.group_id as usize))
                            .is_none_or(|&bound| !(1..bound).contains(&i64::from(page.block_id)))
                }
                _ => true,
            })
        {
            return miss();
        }
        let hashes = end as usize / layout.contract.plan.prefix_granularity as usize;
        if hashes > event.prefix_hashes.len() {
            return miss();
        }
        event.tokens.truncate(end as usize);
        event.prefix_hashes.truncate(hashes);
        event.num_tokens = end;
        event.max_tokens = end;
        event.pages = answer.pages;
        let pages = event.pages.clone();
        // Use precomputed total bytes per (group, tier) across all source members
        // as a conservative upper bound without re-scanning field geometry.
        // Validate before consuming `self.next` so miss paths never leave a gap
        // in the issued offer sequence.
        let Some(bytes) = pages.iter().try_fold(0u64, |total, page| {
            let page_bytes = layout.page_bytes(page.group_id, page.tier)?;
            Some(total.saturating_add(page_bytes))
        }) else {
            tracing::warn!("peer offer referenced out-of-range group_id; answering as miss");
            return miss();
        };
        // Only the leader issues, with no skipped sequence numbers. The local
        // collective distributes this same record before any PIN can acquire it.
        let id = self.next;
        let Some(next) = id.checked_add(1) else {
            return miss();
        };
        self.next = next;
        let offer = Offer {
            id,
            end,
            manifest: manifest(&pages),
            submit_ms: Offer::window_ms(bytes),
        };
        let identity = prefix(&event.tokens);
        self.records.insert(
            key.clone(),
            Record {
                offer: offer.clone(),
                query: hash,
                checkpoint: event,
                prefix: identity,
                phase: Phase::Soft,
                held: false,
                unpin_retry_us: 0,
                votes: vec![None; layout.members.len()],
                until: now.saturating_add(2_000_000),
            },
        );
        Message::Offered(key.clone(), Some((offer, identity, pages)))
    }

    // Only the leader queries. Install the same proposed end and full manifest
    // on all members before applying inbound PIN or RELEASE from that round.
    pub fn install(
        &mut self,
        lookup: &Message,
        answer: &Message,
        grain: i64,
        width: usize,
        now: i64,
    ) {
        let (Message::Lookup(k, _, _, _, p), Message::Offered(other, Some((o, digest, pages)))) =
            (lookup, answer)
        else {
            return;
        };
        if k != other
            || self
                .records
                .get(k)
                .is_some_and(|r| r.phase != Phase::Soft || r.offer.id >= o.id)
        {
            return;
        }
        let lease = PeerLeaseView {
            reader: k.reader.name.clone(),
            id: k.lease,
        };
        let mut checkpoint = p.lookup_event(&lease);
        checkpoint.tokens.truncate(o.end as usize);
        checkpoint
            .prefix_hashes
            .truncate(o.end as usize / grain as usize);
        checkpoint.max_tokens = o.end;
        checkpoint.num_tokens = o.end;
        checkpoint.pages = pages.clone();
        self.records.insert(
            k.clone(),
            Record {
                offer: o.clone(),
                query: Sha256::digest(lookup.encode()).into(),
                checkpoint,
                prefix: *digest,
                phase: Phase::Soft,
                held: false,
                unpin_retry_us: 0,
                votes: vec![None; width],
                until: now.saturating_add(2_000_000),
            },
        );
    }

    pub fn pin(
        &mut self,
        k: &Key,
        o: &Offer,
        s: &mut Scheduler,
        pusher: &dyn PagePusher,
        replica_can_serve_disk: bool,
        now: i64,
    ) -> (Option<Message>, Option<Vote>) {
        let no = || {
            (
                None,
                Some(Vote {
                    key: k.clone(),
                    offer: o.id,
                    stage: PINNED,
                    value: 0,
                }),
            )
        };
        let expired = || (Some(Message::Expired(k.clone(), o.clone())), None);
        let Some(r) = self.records.get_mut(k) else {
            // A forgotten offer cannot grant a PIN. Let the reader look it up
            // once more and validate the exact pages under a fresh offer.
            return expired();
        };
        if *o != r.offer {
            return no();
        }
        match r.phase {
            Phase::Soft if r.until <= now => expired(),
            Phase::Soft => {
                r.phase = Phase::Preparing;
                r.until = now.saturating_add(2_000_000);
                let disk_ok = !r.checkpoint.pages.iter().any(|p| p.tier == PeerTier::Disk)
                    || replica_can_serve_disk;
                r.held = disk_ok
                    && self.device_pin_gate.allows(&r.checkpoint.pages)
                    && s.pin_peer_offer(&r.checkpoint, now).unwrap_or(false);
                if r.held {
                    // Authorize this offer on the holder's push endpoint before
                    // voting PINNED so every member is ready before Grant leaves
                    // rank 0. Refused or closed offers revoke it before unpinning.
                    pusher.activate_offer_for(
                        k.holder.incarnation,
                        k.holder.epoch,
                        r.offer.id,
                        &r.checkpoint.pages,
                        r.offer.submit_window(),
                    );
                }
                (
                    None,
                    Some(Vote {
                        key: k.clone(),
                        offer: o.id,
                        stage: PINNED,
                        value: r.held as u8,
                    }),
                )
            }
            Phase::Granted => (Some(Message::Grant(k.clone(), o.clone(), true)), None),
            Phase::Preparing => (None, None),
            _ => no(),
        }
    }
    pub fn close(
        &mut self,
        k: &Key,
        id: u64,
        d: Disposition,
        pusher: &dyn PagePusher,
        now: i64,
    ) -> (Option<Message>, Option<Vote>) {
        let ack = |c| (Some(Message::Ack(k.clone(), id, d, c)), None);
        let Some(r) = self.records.get_mut(k) else {
            // Issued ids never recur within this generation. A record with a
            // pending vote or a ticket cannot be evicted. Only the leader
            // replies, and GONE can end cleanup but cannot authorize a hit.
            return ack(
                if id > 0 && id < self.next && self.records.values().all(|r| r.offer.id != id) {
                    Closure::Gone
                } else {
                    Closure::Unknown
                },
            );
        };
        if id != r.offer.id {
            return ack(Closure::Conflict);
        }
        match r.phase {
            Phase::Closing(prev) | Phase::Closed(prev) if prev != d => {
                return ack(Closure::Conflict)
            }
            Phase::Closing(_) if r.phase.cleanup(now, r.until, 0, &r.votes).is_none() => {
                return (None, None)
            }
            Phase::Closing(_) => (),
            Phase::Closed(_) => return ack(Closure::Closed),
            Phase::Granted => (),
            _ if d == Disposition::Complete => return ack(Closure::Conflict),
            _ => (),
        }
        r.phase = Phase::Closing(d);
        r.votes.fill(None);
        // Revoke push authorization and cancel/drain any in-flight Disk pushes
        // BEFORE releasing scheduler pins. Do NOT call `close_peer_offer` here:
        // on mirrored TP/KVP schedulers, all members must unpin in lockstep on
        // the exact same round once every member votes `CLOSED = 1` (drained).
        let drained = pusher.cancel_offer(k.holder.incarnation, k.holder.epoch, id);
        r.until = now.saturating_add(1_000_000);
        (
            None,
            Some(Vote {
                key: k.clone(),
                offer: id,
                stage: CLOSED,
                value: drained as u8,
            }),
        )
    }
    pub fn vote(
        &mut self,
        rank: usize,
        v: &Vote,
        s: &mut Scheduler,
        replica_can_serve_disk: bool,
        now: i64,
    ) -> Option<Message> {
        self.vote_with(rank, v, replica_can_serve_disk, now, |lease, t| {
            s.close_peer_offer(lease, t).map_err(|e| e.to_string())
        })
    }

    fn vote_with(
        &mut self,
        rank: usize,
        v: &Vote,
        replica_can_serve_disk: bool,
        now: i64,
        close_pin: impl FnMut(&PeerLeaseView, i64) -> Result<bool, String>,
    ) -> Option<Message> {
        let r = self.records.get_mut(&v.key)?;
        if r.offer.id != v.offer
            || !matches!(
                (r.phase, v.stage),
                (Phase::Preparing, PINNED) | (Phase::Closing(_), CLOSED)
            )
        {
            return None;
        }
        let slot = r.votes.get_mut(rank)?;
        if slot.is_some() {
            return None;
        }
        *slot = Some(v.value);
        if !r.votes.iter().all(Option::is_some) {
            return None;
        }
        let ok = r.votes.iter().all(|v| *v == Some(1));
        match r.phase {
            Phase::Preparing => {
                // Re-check replica Disk availability in lockstep on the grant
                // round so a Disk breakdown or quarantine between PIN and vote
                // tallying refuses the Disk offer cleanly instead of granting it.
                let ok = ok
                    && (replica_can_serve_disk
                        || !r.checkpoint.pages.iter().any(|p| p.tier == PeerTier::Disk));
                if ok {
                    r.phase = Phase::Granted;
                    // Every reader starts its submit window before its READY
                    // vote, hence before this grant even if delivery is delayed.
                    r.until = now.saturating_add(r.offer.submit_window().as_micros() as i64);
                }
                Some(Message::Grant(v.key.clone(), r.offer.clone(), ok))
            }
            Phase::Closing(d) if ok => {
                // Every member has drained or crossed the bound for its revoked
                // Disk pushes. Release scheduler pins in lockstep
                // on the exact same round across all mirrored members. If
                // `close_peer_offer` unexpectedly fails, retain `held = true`
                // so the record stays unpruned and `expire()` retries release.
                if r.held && !try_release_pin(r, now, close_pin) {
                    r.unpin_retry_us = now.saturating_add(1_000_000);
                }
                r.phase = Phase::Closed(d);
                r.until = now.saturating_add(60_000_000);
                Some(Message::Ack(v.key.clone(), v.offer, d, Closure::Closed))
            }
            Phase::Closing(_) => {
                // At least one member is still draining Disk pushes; keep pins
                // held uniformly on all members and pull the collective retry
                // deadline in using shared round time `now`.
                r.until = r.until.min(now.saturating_add(50_000));
                None
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod verification {
    use super::*;
    use crate::peer::push::PushItem;
    use crate::peer::servicer::{empty_event, DevicePinGate};
    use std::time::Duration;

    struct DummyPusher;
    impl PagePusher for DummyPusher {
        fn push(
            &self,
            _: (u64, u64, u64),
            _: &str,
            _: &str,
            _: Duration,
            _: Vec<PushItem>,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn orphan_close_respects_the_backend_bound_and_preserves_failed_close_votes() {
        let cutoff = 30_000_000;
        let votes = [Some(1), None];
        assert_eq!(Phase::Granted.cleanup(i64::MAX, cutoff, 0, &votes), None);
        assert_eq!(
            Phase::Granted.cleanup(cutoff + 9_999, cutoff, 10, &votes),
            None
        );
        assert_eq!(
            Phase::Granted.cleanup(cutoff + 10_000, cutoff, 10, &votes),
            Some(Disposition::Abort)
        );
        assert_eq!(
            Phase::Preparing.cleanup(cutoff, cutoff, 0, &votes),
            Some(Disposition::Abort)
        );
        let phase = Phase::Closing(Disposition::Complete);
        assert_eq!(phase.cleanup(cutoff, cutoff, 0, &votes), None);
        assert_eq!(
            phase.cleanup(cutoff, cutoff, 0, &[Some(1), Some(0)]),
            Some(Disposition::Complete)
        );
    }

    #[test]
    fn closed_offer_with_failed_unpin_stays_active_and_retries_until_released() {
        let mut offers = Offers::new(Arc::new(DevicePinGate::default()));
        let gen = |name: &str| Generation {
            name: name.into(),
            incarnation: 1,
            epoch: 1,
        };
        let key = Key {
            reader: gen("reader"),
            holder: gen("holder"),
            lease: 42,
        };
        offers.records.insert(
            key.clone(),
            Record {
                offer: Offer {
                    id: 7,
                    end: 4,
                    manifest: [0; 32],
                    submit_ms: Offer::window_ms(0),
                },
                query: [0; 32],
                checkpoint: empty_event(),
                prefix: [0; 32],
                phase: Phase::Closing(Disposition::Complete),
                held: true,
                unpin_retry_us: 0,
                votes: vec![None],
                until: 1_000_000,
            },
        );
        let vote = Vote {
            key: key.clone(),
            offer: 7,
            stage: CLOSED,
            value: 1,
        };
        // Simulated failure on initial close_peer_offer: transition to Closed,
        // emit Ack, but retain `held = true` and schedule retry at now + 1s.
        let ack = offers.vote_with(0, &vote, true, 1_000_000, |_, _| {
            Err("transient fault".into())
        });
        assert!(matches!(
            ack,
            Some(Message::Ack(_, 7, Disposition::Complete, Closure::Closed))
        ));
        assert_eq!(offers.active_count(), 1);
        assert!(offers.records[&key].held);

        let pusher = DummyPusher;
        let mut calls = 0usize;
        // Before retry deadline (`1_500_000 < 2_000_000`), do not retry yet.
        let votes = offers.expire_with(1_500_000, 0, &pusher, |_, _| {
            calls += 1;
            Ok(true)
        });
        assert!(votes.is_empty());
        assert_eq!(calls, 0);
        assert_eq!(offers.active_count(), 1);

        // Even past `until` (`61_000_000`), if retry returns `Ok(false)` the
        // record stays retained and active instead of silently leaking pins.
        let votes = offers.expire_with(65_000_000, 0, &pusher, |_, _| {
            calls += 1;
            Ok(false)
        });
        assert!(votes.is_empty());
        assert_eq!(calls, 1);
        assert!(offers.offer_id(&key).is_some());
        assert_eq!(offers.active_count(), 1);

        // Next retry after 1s succeeds -> clears `held` and prunes expired record.
        let votes = offers.expire_with(66_000_000, 0, &pusher, |_, _| {
            calls += 1;
            Ok(true)
        });
        assert!(votes.is_empty());
        assert_eq!(calls, 2);
        assert!(offers.offer_id(&key).is_none());
        assert_eq!(offers.active_count(), 0);
    }

    #[test]
    fn preparing_disk_offer_is_refused_when_replica_loses_disk_before_grant() {
        let mut offers = Offers::new(Arc::new(DevicePinGate::default()));
        let gen = |name: &str| Generation {
            name: name.into(),
            incarnation: 1,
            epoch: 1,
        };
        let key = Key {
            reader: gen("reader"),
            holder: gen("holder"),
            lease: 99,
        };
        let mut checkpoint = empty_event();
        checkpoint.pages.push(ts_scheduler::PeerPageView {
            group_id: 0,
            slot: 0,
            tier: PeerTier::Disk,
            block_id: 1,
            slot_gen: 1,
        });
        let offer = Offer {
            id: 11,
            end: 16,
            manifest: [0; 32],
            submit_ms: Offer::window_ms(0),
        };
        offers.records.insert(
            key.clone(),
            Record {
                offer: offer.clone(),
                query: [0; 32],
                checkpoint,
                prefix: [0; 32],
                phase: Phase::Preparing,
                held: true,
                unpin_retry_us: 0,
                votes: vec![Some(1), None],
                until: 2_000_000,
            },
        );
        let vote = Vote {
            key: key.clone(),
            offer: 11,
            stage: PINNED,
            value: 1,
        };
        // Even with unanimous PINNED=1 votes, Disk unavailability on the grant
        // round must refuse the Disk offer cleanly instead of transitioning to Granted.
        let reply = offers.vote_with(1, &vote, false, 1_000_000, |_, _| Ok(true));
        assert_eq!(reply, Some(Message::Grant(key.clone(), offer, false)));
        assert_eq!(offers.records[&key].phase, Phase::Preparing);

        // Host-only offers still grant when Disk is unavailable.
        let host_key = Key {
            reader: gen("reader"),
            holder: gen("holder"),
            lease: 100,
        };
        let mut host_checkpoint = empty_event();
        host_checkpoint.pages.push(ts_scheduler::PeerPageView {
            group_id: 0,
            slot: 0,
            tier: PeerTier::Host,
            block_id: 1,
            slot_gen: 0,
        });
        let host_offer = Offer {
            id: 12,
            end: 16,
            manifest: [0; 32],
            submit_ms: Offer::window_ms(0),
        };
        offers.records.insert(
            host_key.clone(),
            Record {
                offer: host_offer.clone(),
                query: [0; 32],
                checkpoint: host_checkpoint,
                prefix: [0; 32],
                phase: Phase::Preparing,
                held: true,
                unpin_retry_us: 0,
                votes: vec![None],
                until: 2_000_000,
            },
        );
        let host_vote = Vote {
            key: host_key.clone(),
            offer: 12,
            stage: PINNED,
            value: 1,
        };
        let host_reply = offers.vote_with(0, &host_vote, false, 1_000_000, |_, _| Ok(true));
        assert_eq!(
            host_reply,
            Some(Message::Grant(host_key.clone(), host_offer, true))
        );
        assert_eq!(offers.records[&host_key].phase, Phase::Granted);
    }

    #[test]
    fn lookup_caps_offers_at_manifest_row_limit_so_reports_always_decode() {
        use crate::peer::{
            geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
            registered::Member,
            wire::Prompt,
        };

        let contract = serde_json::json!({
            "plan": {
                "prefix_granularity": 16,
                "lcm_block_bytes": 64,
                "num_lcm_blocks": 16,
                "groups": [
                    { "group_id": "g0", "cache_blocks_per_lcm_block": 1, "page_count": 17 },
                    { "group_id": "g1", "cache_blocks_per_lcm_block": 1, "page_count": 17 }
                ],
                "planes": [
                    { "plane_id": "p0", "bytes_per_lcm_block": 64, "arena_offset_bytes": 0 },
                    { "plane_id": "p1", "bytes_per_lcm_block": 64, "arena_offset_bytes": 1024 }
                ],
                "fields": [
                    {
                        "group_id": "g0",
                        "field_id": "layer.0.kv",
                        "plane_id": "p0",
                        "shape": [16, 4],
                        "dtype": "uint8",
                        "field_offset_bytes": 0,
                        "page_stride_bytes": 64
                    },
                    {
                        "group_id": "g1",
                        "field_id": "layer.1.kv",
                        "plane_id": "p1",
                        "shape": [16, 4],
                        "dtype": "uint8",
                        "field_offset_bytes": 0,
                        "page_stride_bytes": 64
                    }
                ]
            },
            "group_specs": [
                {
                    "group_id": "g0",
                    "attn_kind": "full_history",
                    "rows_per_page": 16,
                    "entry_stride_tokens": 1,
                    "replayable": false,
                    "transfer_policy": "full_suffix",
                    "shard_count": 1
                },
                {
                    "group_id": "g1",
                    "attn_kind": "full_history",
                    "rows_per_page": 16,
                    "entry_stride_tokens": 1,
                    "replayable": false,
                    "transfer_policy": "full_suffix",
                    "shard_count": 1
                }
            ],
            "transfer_schema": {
                "fields": []
            }
        })
        .to_string()
        .into_bytes();
        let member = Member {
            geometry: RankGeometry {
                session: "holder:5000".into(),
                device: vec![
                    DeviceField {
                        group_id: 0,
                        field_id: "layer.0.kv".into(),
                        address: 0x10000,
                        page_stride: 64,
                        bytes: 64,
                    },
                    DeviceField {
                        group_id: 1,
                        field_id: "layer.1.kv".into(),
                        address: 0x20000,
                        page_stride: 64,
                        bytes: 64,
                    },
                ],
                host: Some(HostPool {
                    address: 0x30000,
                    groups: vec![
                        HostGroup {
                            parent_bytes: 64,
                            packing: 1,
                            block_bytes: 64,
                            field_offsets: vec![("layer.0.kv".into(), 0)],
                        },
                        HostGroup {
                            parent_bytes: 64,
                            packing: 1,
                            block_bytes: 64,
                            field_offsets: vec![("layer.1.kv".into(), 0)],
                        },
                    ],
                }),
                push: Some("holder:5001".into()),
            },
            bounds: vec![1_000_000, 1_000_000],
            disk_bounds: Vec::new(),
            regions: vec![(0x10000, 0x100000)],
        };
        let layout = Replica::register([5; 32], &contract, &[member.encode(0)], true).unwrap();
        assert_eq!(layout.page_bytes(0, PeerTier::Device), Some(64));
        assert_eq!(layout.page_bytes(1, PeerTier::Host), Some(64));
        assert_eq!(layout.page_bytes(99, PeerTier::Host), None);

        let gen = |name: &str| Generation {
            name: name.into(),
            incarnation: 1,
            epoch: 1,
        };
        let local = gen("holder:1");
        let make_lookup = |lease: u64, blocks: usize| {
            let max_tokens = (blocks * 16) as i32;
            let key = Key {
                reader: gen("reader:1"),
                holder: local.clone(),
                lease,
            };
            let msg = Message::Lookup(
                key.clone(),
                layout.semantic,
                layout.digest,
                layout.digest,
                Prompt {
                    prefix_hashes: (0..blocks).map(|i| format!("h{i}")).collect(),
                    tokens: vec![1; max_tokens as usize],
                    max_tokens,
                },
            );
            (key, msg)
        };
        // Simulate 2 full-history groups (2 rows per 16-token block):
        // - 32_768 blocks = 65_536 rows (exact MAX_MANIFEST_ROWS)
        // - 32_769 blocks = 65_538 rows (exceeds MAX_MANIFEST_ROWS by 2; capped to 32_768 blocks)
        let synth_answer = |candidate: &PeerEventView, extra_row_on_max: bool| {
            let blocks = (candidate.max_tokens as usize) / 16;
            let mut pages = Vec::with_capacity(blocks * 2 + usize::from(extra_row_on_max));
            for slot in 0..blocks {
                pages.push(PeerPageView {
                    group_id: 0,
                    slot: slot as i32,
                    tier: PeerTier::Host,
                    block_id: (slot + 1) as i32,
                    slot_gen: 0,
                });
                pages.push(PeerPageView {
                    group_id: 1,
                    slot: slot as i32,
                    tier: PeerTier::Host,
                    block_id: (slot + 1) as i32,
                    slot_gen: 0,
                });
            }
            if extra_row_on_max {
                pages.push(PeerPageView {
                    group_id: 0,
                    slot: blocks as i32,
                    tier: PeerTier::Host,
                    block_id: (blocks + 1) as i32,
                    slot_gen: 0,
                });
            }
            PeerAnswerView {
                lease: candidate.lease.clone(),
                kind: ts_scheduler::PeerAnswerKind::Lookup,
                num_tokens: candidate.max_tokens,
                held: false,
                pages,
            }
        };

        let mut offers = Offers::new(Arc::new(DevicePinGate::default()));

        // Case 0: Out-of-range group_id answers as a miss without consuming an
        // offer id, so close() still classifies id=1 as Unknown (not Gone) and
        // the next valid offer receives id=1.
        let (key_bad, lookup_bad) = make_lookup(0, 1);
        let reply_bad = offers.lookup_with(
            &key_bad,
            &local,
            &layout,
            false,
            &lookup_bad,
            1_000_000,
            |candidate, _| PeerAnswerView {
                lease: candidate.lease.clone(),
                kind: ts_scheduler::PeerAnswerKind::Lookup,
                num_tokens: candidate.max_tokens,
                held: false,
                pages: vec![PeerPageView {
                    group_id: 99,
                    slot: 0,
                    tier: PeerTier::Host,
                    block_id: 1,
                    slot_gen: 0,
                }],
            },
        );
        assert!(matches!(reply_bad, Message::Offered(_, None)));
        let (ack_bad, vote_bad) =
            offers.close(&key_bad, 1, Disposition::Abort, &DummyPusher, 1_000_000);
        assert!(vote_bad.is_none());
        assert_eq!(
            ack_bad,
            Some(Message::Ack(
                key_bad,
                1,
                Disposition::Abort,
                Closure::Unknown
            ))
        );

        // Case 1: Exactly 65,536 rows -> offered in full with id=1 and round-trips cleanly.
        let (key_exact, lookup_exact) = make_lookup(1, MAX_MANIFEST_ROWS / 2);
        let reply_exact = offers.lookup_with(
            &key_exact,
            &local,
            &layout,
            false,
            &lookup_exact,
            1_000_000,
            |candidate, _| synth_answer(candidate, false),
        );
        let decoded_exact = Message::decode(&reply_exact.encode(), true).unwrap();
        assert_eq!(decoded_exact, reply_exact);
        match decoded_exact {
            Message::Offered(_, Some((offer, _, pages))) => {
                assert_eq!(offer.id, 1);
                assert_eq!(pages.len(), MAX_MANIFEST_ROWS);
                assert_eq!(offer.end, (MAX_MANIFEST_ROWS / 2 * 16) as i32);
            }
            other => panic!("expected full offer at 65,536 rows, got {other:?}"),
        }

        // Case 2: 65,537 rows on full lookup -> capped cleanly to <= 65,536 rows at a
        // valid checkpoint boundary so Message::decode succeeds without PeerError::Report.
        let (key_over, lookup_over) = make_lookup(2, MAX_MANIFEST_ROWS / 2 + 1);
        let full_tokens = (MAX_MANIFEST_ROWS / 2 + 1) as i32 * 16;
        let reply_over = offers.lookup_with(
            &key_over,
            &local,
            &layout,
            false,
            &lookup_over,
            1_000_000,
            |candidate, _| {
                if candidate.max_tokens == full_tokens {
                    // Produce exactly 65,537 rows on the uncapped lookup.
                    let mut ans = synth_answer(
                        &PeerEventView {
                            max_tokens: (MAX_MANIFEST_ROWS / 2 * 16) as i32,
                            ..candidate.clone()
                        },
                        true,
                    );
                    ans.num_tokens = full_tokens;
                    ans
                } else {
                    synth_answer(candidate, false)
                }
            },
        );
        let decoded_over = Message::decode(&reply_over.encode(), true).unwrap();
        assert_eq!(decoded_over, reply_over);
        match decoded_over {
            Message::Offered(_, Some((offer, _, pages))) => {
                assert_eq!(pages.len(), MAX_MANIFEST_ROWS);
                assert_eq!(offer.end, (MAX_MANIFEST_ROWS / 2 * 16) as i32);
            }
            other => panic!("expected capped offer for 65,537 rows, got {other:?}"),
        }

        // Case 3: DevicePinGate truncates unconfirmed tail Device copy pages to
        // the longest confirmed prefix, and returns `Offered(None)` when page 0
        // itself is gated (including invalidating an existing cached soft offer).
        let gate = Arc::new(DevicePinGate::default());
        let mut gated_offers = Offers::new(gate.clone());
        let synth_device = |candidate: &PeerEventView| {
            let blocks = candidate.max_tokens / 16;
            let pages = (0..blocks)
                .map(|slot| PeerPageView {
                    group_id: 0,
                    slot,
                    tier: PeerTier::Device,
                    block_id: slot + 1,
                    slot_gen: 0,
                })
                .collect();
            PeerAnswerView {
                lease: candidate.lease.clone(),
                kind: ts_scheduler::PeerAnswerKind::Lookup,
                num_tokens: blocks * 16,
                held: false,
                pages,
            }
        };

        // First populate a 4-page (64-token) cached soft offer while ungated.
        let (key_gate, lookup_gate) = make_lookup(10, 4);
        let initial_reply = gated_offers.lookup_with(
            &key_gate,
            &local,
            &layout,
            false,
            &lookup_gate,
            1_000_000,
            |candidate, _| synth_device(candidate),
        );
        match initial_reply {
            Message::Offered(_, Some((offer, _, pages))) => {
                assert_eq!(offer.id, 1);
                assert_eq!(offer.end, 64);
                assert_eq!(pages.len(), 4);
            }
            other => panic!("expected full 4-page soft offer, got {other:?}"),
        }

        // Now gate tail block_id = 4 (slot 3): repeating the lookup must drop
        // the now-blocked cached soft offer and truncate cleanly to 3 pages (48 tokens).
        gate.record_unconfirmed_copies(
            1,
            &[ts_scheduler::CopyDestinationPage {
                group_id: 0,
                block_id: 4,
            }],
        );
        let truncated_reply = gated_offers.lookup_with(
            &key_gate,
            &local,
            &layout,
            false,
            &lookup_gate,
            1_000_100,
            |candidate, _| synth_device(candidate),
        );
        match truncated_reply {
            Message::Offered(_, Some((offer, _, pages))) => {
                assert_eq!(offer.id, 2);
                assert_eq!(offer.end, 48);
                assert_eq!(pages.len(), 3);
                assert!(pages.iter().all(|p| p.block_id <= 3));
            }
            other => panic!("expected truncated 3-page offer, got {other:?}"),
        }

        // Gate block_id = 1 (page 0): lookup must return `Offered(None)` without
        // consuming an offer ID.
        gate.record_unconfirmed_copies(
            2,
            &[ts_scheduler::CopyDestinationPage {
                group_id: 0,
                block_id: 1,
            }],
        );
        let (key_page0, lookup_page0) = make_lookup(11, 4);
        let miss_reply = gated_offers.lookup_with(
            &key_page0,
            &local,
            &layout,
            false,
            &lookup_page0,
            1_000_200,
            |candidate, _| synth_device(candidate),
        );
        assert_eq!(miss_reply, Message::Offered(key_page0, None));
        assert_eq!(gated_offers.next, 3);
    }
}
