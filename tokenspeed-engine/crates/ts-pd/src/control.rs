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

//! The PD transfer peer, and the EPD embedding receiver, as the scheduling
//! loop sees them: requests register at admission, and every round the
//! replica agrees on which transfers changed state.

use std::time::{Duration, Instant, SystemTime};

use ts_collective::{Group, Mesh};

use crate::batch::BatchRows;

/// How long a failed or cancelled transfer may take to stop before its peer
/// warns that the request's pages are still pinned.
pub(crate) const DRAIN_STALL: Duration = Duration::from_secs(30);

/// Opt-in environment variable enabling time-based force-retirement of
/// uncertain native writes after this many seconds. Unset or `0` disables it
/// (preserving the default strict DMA-fence invariant).
///
/// Caveat: time-based expiry cannot prove hardware DMA cancellation (a very
/// late RDMA write could still overwrite a reused slot), and on the EPD
/// receiver side it expires relative to local failure while keeping slotless
/// `Cancel` retries alive until the encode rank acknowledges. Remove once
/// Mooncake confirms drained write retirement natively.
pub(crate) const UNSAFE_RETIREMENT_TIMEOUT_ENV: &str = "TOKENSPEED_UNSAFE_RETIREMENT_TIMEOUT_SECS";

pub(crate) fn unsafe_retirement_timeout() -> Option<Duration> {
    parse_unsafe_retirement_timeout(std::env::var(UNSAFE_RETIREMENT_TIMEOUT_ENV).ok().as_deref())
}

fn parse_unsafe_retirement_timeout(raw: Option<&str>) -> Option<Duration> {
    let text = raw?.trim();
    if text.is_empty() || text == "0" {
        return None;
    }
    match text.parse::<u64>() {
        Ok(secs) if secs > 0 => Some(Duration::from_secs(secs)),
        _ => {
            tracing::error!(
                env = UNSAFE_RETIREMENT_TIMEOUT_ENV,
                value = text,
                "ignoring invalid unsafe retirement timeout; expected a positive integer number of seconds"
            );
            None
        }
    }
}

/// How often a frozen round refreshes the rank-wide diagnostics. The paused
/// loop runs every millisecond, and unchanged gauges need no refresh.
pub(crate) const OBSERVE_DIAGNOSTICS: Duration = Duration::from_secs(1);

/// How often an unacknowledged cancellation is retransmitted, and how often
/// failed rooms are scanned for one. One interval paces both sides.
pub(crate) const CANCEL_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// A failed or cancelled transfer whose readers or writers may still touch
/// its request's pages ([`PdEvent::Stopped`] has not been reported).
pub(crate) struct Draining {
    pub(crate) rid: String,
    pub(crate) room: u64,
    pub(crate) since: Instant,
}

/// The transfers draining for [`DRAIN_STALL`] or longer, as log entries; at
/// most once per [`DRAIN_STALL`] (`logged_at`). One that never stops (a
/// write whose DMA may still land, a peer lost mid-drain) keeps its pages
/// pinned and holds off a cache release until a Decode revocation fences its
/// writers, where the transport allows one.
pub(crate) fn stalled_drains<'a>(
    draining: impl IntoIterator<Item = &'a Draining>,
    logged_at: &mut Option<Instant>,
    now: Instant,
) -> Vec<String> {
    if logged_at.is_some_and(|at| now - at < DRAIN_STALL) {
        return Vec::new();
    }
    let stalled: Vec<String> = draining
        .into_iter()
        .filter(|drain| now - drain.since >= DRAIN_STALL)
        .take(8)
        .map(|drain| {
            format!(
                "{}(room={}, age={:.0}s)",
                drain.rid,
                drain.room,
                (now - drain.since).as_secs_f64()
            )
        })
        .collect();
    if !stalled.is_empty() {
        *logged_at = Some(now);
    }
    stalled
}

/// Where a request's peer node reaches it: the prefill deployment's
/// bootstrap server and the request's room.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootstrapInfo {
    /// The bootstrap server's host.
    pub host: String,
    /// Its port.
    pub port: u16,
    /// The room both nodes know the request by.
    pub room: u64,
}

/// A D-role request whose KV landed.
#[derive(Clone, PartialEq)]
pub struct RemotePrefill {
    /// The request.
    pub rid: String,
    /// The prefill node's first token: a landing without one is a failed
    /// transfer, as the request's first decode feeds on it.
    pub bootstrap_token: i32,
    /// Prompt tokens the prefill node served from its cache.
    pub cached_tokens: i64,
    /// The first token's logprob, if the prefill node sent one.
    pub bootstrap_logprob: Option<f64>,
    /// Owned packed full-vocabulary Top-K row for the first output token.
    pub bootstrap_topk_row: Option<Vec<u8>>,
    /// The prefill node's drafter candidates, if any.
    pub spec_candidate_ids: Option<Vec<i32>>,
    /// The request's slot here.
    pub request_pool_index: i32,
    /// Local observation after KV and bootstrap arrived, before emitting the event.
    pub kv_ready_at: (SystemTime, Instant),
}

// Preserve the existing transfer debug record: response-only timings are not logged.
impl std::fmt::Debug for RemotePrefill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemotePrefill")
            .field("rid", &self.rid)
            .field("bootstrap_token", &self.bootstrap_token)
            .field("cached_tokens", &self.cached_tokens)
            .field("bootstrap_logprob", &self.bootstrap_logprob)
            .field("spec_candidate_ids", &self.spec_candidate_ids)
            .field("request_pool_index", &self.request_pool_index)
            .finish()
    }
}

/// A transfer whose state the replica agreed changed.
#[derive(Debug, Clone, PartialEq)]
pub enum PdEvent {
    /// The request may be admitted. D role: its peers are connected and,
    /// when the prefill node defers the decode allocation, that node holds every
    /// page of the prompt. P role under early decode allocation: every
    /// decode rank allocated its destination. Deferred P requests are
    /// schedulable on submission and do not receive this event.
    Bootstrapped(String),
    /// P role, deferred decode allocation: every decode rank allocated
    /// the request's destination.
    DestinationReady(String),
    /// The request's transfer failed. Its readers or writers may still be
    /// stopping: [`PdEvent::Stopped`] follows.
    Failed(String),
    /// A failed or cancelled transfer stopped on every member: no reader or
    /// writer touches the request's pages any more.
    Stopped(String),
    /// P role: the request's KV reached the decode node.
    Succeeded(String),
    /// D role: the request's KV landed.
    RemotePrefillDone(RemotePrefill),
}

/// A PD failure the engine cannot serve past.
#[derive(Debug, thiserror::Error)]
pub enum PdError {
    /// The replica could not agree.
    #[error(transparent)]
    Collective(#[from] ts_collective::Error),
    /// The transfer peer broke.
    #[error("PD transfer: {0}")]
    Peer(String),
}

/// The transfer peer's control face.
pub trait TransferPeer {
    /// Track an admitted request, before the scheduler can plan it.
    fn register(&mut self, rid: &str, bootstrap: &BootstrapInfo) -> Result<(), PdError>;

    /// A gated decode must reach the exact P route that reported its embeddings ready.
    fn register_at_route(
        &mut self,
        rid: &str,
        bootstrap: &BootstrapInfo,
        version: Option<String>,
    ) -> Result<(), PdError> {
        if version.is_some() {
            return Err(PdError::Peer(
                "transfer peer cannot validate an EPD readiness route".into(),
            ));
        }
        self.register(rid, bootstrap)
    }

    /// The transfers whose state changed since the last poll, as every
    /// member of `replica` sees them: a rank reports the least advanced
    /// state any member holds. Every member calls this in the same rounds.
    fn poll(&mut self, mesh: &mut Mesh, replica: &Group) -> Result<Vec<PdEvent>, PdError>;

    /// Advance recovery that must not wait for a poll: send the cancellations
    /// failed rooms owe, start a due revocation, and report gauges and
    /// throttled diagnostics. The scheduling loop calls this in frozen rounds
    /// too, where it skips `poll`, because native writes and revocation
    /// threads keep running while forward planning is paused. Recovery state
    /// may advance; request scheduling state and events do not.
    ///
    /// Required: a peer that stopped advancing recovery in frozen rounds
    /// would strand deliveries silently, so there is no default.
    fn observe(&mut self);

    /// P role: send completed prompts' KV to their destinations once their
    /// final chunk's completion fence has landed.
    fn send_remote_decode(&mut self, rows: BatchRows) -> Result<(), PdError> {
        let _ = rows;
        Err(PdError::Peer(
            "transfer peer cannot send remote decodes".into(),
        ))
    }

    /// P role: a committed prompt's usage, sent with its completion: the
    /// prompt tokens served from the cache and the first token's scores.
    fn record_usage(
        &mut self,
        rid: &str,
        cached_tokens: i64,
        bootstrap_logprob: Option<f64>,
        bootstrap_topk_row: Option<&[u8]>,
    );

    /// The scheduling loop ended `rid` while its transfer may still run:
    /// stop it. Unless it succeeds first, [`PdEvent::Stopped`] reports it
    /// once every reader and writer stopped. Every member calls this for the
    /// same requests in the same rounds.
    fn cancel(&mut self, rid: &str);

    /// A transfer is still tracked or stopping: it may yet read or write
    /// the cache.
    fn has_in_flight(&self) -> bool;

    /// Whether a tracked (including draining) request already owns `room`.
    /// Decided solely from replica-identical loop state, never from worker
    /// threads.
    fn has_room(&self, room: u64) -> bool;

    /// EPD, P role: tell the decode node waiting on room `room` that the
    /// request failed before it could register (its embeddings never
    /// arrived), so its receiver fails instead of waiting. Best effort.
    fn abort_room(&mut self, rid: &str, room: u64);
}

/// EPD: one multimodal item of a request whose embedding an encode node
/// computes, as the request names it (`item.encode_handshake`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingItem {
    /// The item's position among the request's multimodal items.
    pub index: usize,
    /// The encode node's bootstrap server.
    pub host: String,
    /// Its port.
    pub port: u16,
    /// The room the encode node ships the item's embedding under.
    pub room: u64,
    /// The embedding's rows: the item's tokens.
    pub rows: i64,
}

/// EPD: where one received item's rows landed, for the data plane to
/// publish onto the item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandedItem {
    /// The item's position among the request's multimodal items.
    pub index: usize,
    /// The receive slot holding the rows; `None` when this rank received
    /// none (an empty shard).
    pub slot: Option<usize>,
    /// The first row this rank received within the image.
    pub row_start: i64,
    /// The rows it received, packed at the slot's start.
    pub row_count: i64,
    /// The image's rows.
    pub rows: i64,
    /// Owns the HTTP shard's RVQ bytes until the data plane copies them out.
    pub rvq_bytes: Option<bytes::Bytes>,
}

/// EPD: the items of one request whose rows landed since the previous poll.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LandedItems {
    /// The request.
    pub rid: String,
    /// The newly landed items, in the request's item order.
    pub items: Vec<LandedItem>,
}

/// EPD: what one poll of a prefill rank's receiver found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Received {
    /// Every staged request's state on this rank, in staging order: 0
    /// failed or timed out, 1 receiving, 2 its items' rows all landed.
    pub codes: Vec<i64>,
    /// The items whose rows landed since the previous poll: one entry per
    /// request that landed something and in staging order (a request with
    /// nothing new is absent). Each must be published onto its item before
    /// the next poll.
    pub landed: Vec<LandedItems>,
    /// Why each staged request failed, in `codes` order and `None` unless its
    /// code is 0: the item's reason or the wait that expired, on this rank.
    /// A request the replica MIN fails on a peer rank may have no local
    /// reason.
    pub failures: Vec<Option<String>>,
}

/// EPD, a prefill node's first stage: receiving the encode nodes'
/// embeddings of the requests waiting for them, as the scheduling loop
/// drives it. Every member of the replica stages the same requests in the
/// same order and settles the same codes.
pub trait EmbeddingReceiver {
    /// Start receiving `rid`'s items' embeddings.
    fn stage(&mut self, rid: &str, items: &[EmbeddingItem]);

    /// Advance every staged request's receive and report the result. Items
    /// are handed over as they land, so a request with more items than the
    /// pool has slots still progresses: a handed slot returns through
    /// [`EmbeddingReceiver::release`] once the data plane copied it out, and
    /// the next item leases it.
    fn poll(&mut self) -> Received;

    /// Act on the replica-agreed `codes` (`poll` order): forget the settled
    /// requests. A settled request's landed items were already handed over
    /// by `poll`. A published slot stays leased until its encode rank
    /// retires the write; a failure notice alone never frees it.
    fn settle(&mut self, codes: &[i64]);

    /// The data plane copied these slots' rows out: they take new receives.
    fn release(&mut self, slots: &[usize]);

    /// Whether a handed slot awaits its local copy or a cancelled transfer
    /// awaits remote write retirement. Such slots also prevent a memory
    /// release, even after request failure.
    fn awaiting_release(&self) -> bool;

    /// Whether this rank receives only its share of an item's rows, so a
    /// forward needs the other ranks' rows rebuilt first. Every rank of the
    /// replica agrees.
    fn shards(&self) -> bool;

    /// Whether a handed slot's rows have not been copied out yet. Such a slot
    /// returns as soon as the copy finishes, and the round polls it instead
    /// of waiting as an idle one.
    fn copies_pending(&self) -> bool;
}

/// EPD, an encode rank: one item's embedding in its send slot, as the
/// transfer engine reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingChunk {
    /// The room the prefill ranks receive it under.
    pub room: u64,
    /// The rows' address.
    pub source: u64,
    /// The image's rows.
    pub rows: i64,
    /// Elements per row.
    pub hidden: i64,
    /// The rows' dtype (`str(torch.dtype)`).
    pub dtype: String,
    /// The rows' bytes.
    pub nbytes: u64,
    /// The deepstack rows' address; 0 without deepstack.
    pub deepstack_source: u64,
    /// Elements per deepstack row; 0 without deepstack.
    pub deepstack_width: i64,
    /// The deepstack rows' bytes.
    pub deepstack_nbytes: u64,
    /// Host-owned RVQ rows, present only for the HTTP data plane.
    pub rvq_bytes: Option<bytes::Bytes>,
}

/// What the encode loop does with a begun room now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readiness {
    /// Every prefill rank of the room's block asked for its destination:
    /// hand the rows over, which starts the write at once.
    Ready,
    /// The prefill ranks never asked in time: fail the room and give its
    /// admission back without taking a send slot.
    Expired,
    /// The prefill ranks cancelled the room. It already concluded and can
    /// never write, so give its admission back without encoding it or
    /// taking a send slot.
    Cancelled,
    /// The sender no longer tracks the room: it concluded and was reclaimed,
    /// or was never begun here. A queued admission for it cannot be written.
    /// The loop drops it like a cancelled room; the distinction is the
    /// room's outcome, which a cancellation never reports as success.
    Concluded,
    /// Still waiting for the room's prefill ranks.
    Waiting,
}

/// EPD, an encode rank: sending each item's embedding to the prefill ranks
/// that wait for it, as the scheduling loop drives it.
pub trait EmbeddingSender {
    /// Whether the encode data plane must hand over owned host RVQ bytes.
    fn wants_rvq_bytes(&self) -> bool {
        false
    }

    /// `room`'s request arrived; false when another request holds the room or
    /// the prefill ranks cancelled it.
    fn begin(&mut self, room: u64) -> bool;

    /// What the encode loop must do with `room` now. It takes a send slot
    /// only for [`Readiness::Ready`] rooms, so a handed-over item never holds
    /// a send slot while the receive slot it needs waits for that same slot;
    /// an [`Readiness::Expired`] room never takes one at all.
    fn readiness(&self, room: u64) -> Readiness;

    /// Hand over a begun room's rows: they are written once every prefill
    /// rank of the block asked, and must stay in place until the room
    /// concludes.
    fn send(&mut self, chunk: EmbeddingChunk);

    /// Conclude a begun room failed before its rows were handed over,
    /// telling the prefill ranks that asked.
    fn fail(&mut self, room: u64, reason: &str);

    /// Conclude a begun room whose prefill ranks never asked in time, as a
    /// timed-out transfer: the ones that asked are told it failed before its
    /// rows were handed over. A room the prefill ranks already cancelled
    /// keeps that outcome instead of reporting a timeout, and is concluded
    /// now that its admission is gone.
    fn timed_out(&mut self, room: u64);

    /// The begun rooms that concluded since the last call, sent or failed:
    /// their rows' slots take new rows.
    fn concluded(&mut self) -> Vec<u64>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draining(rid: &str, age: Duration, now: Instant) -> Draining {
        Draining {
            rid: rid.to_owned(),
            room: 7,
            since: now - age,
        }
    }

    #[test]
    fn a_drain_past_the_stall_is_reported_once_per_interval() {
        let now = Instant::now() + 2 * DRAIN_STALL;
        let list = [
            draining("young", DRAIN_STALL / 2, now),
            draining("stuck", DRAIN_STALL, now),
        ];
        let mut logged_at = None;
        let stalled = stalled_drains(&list, &mut logged_at, now);
        assert_eq!(stalled.len(), 1);
        assert!(stalled[0].starts_with("stuck(room=7, age="));
        assert_eq!(logged_at, Some(now));
        // Throttled until a whole interval passed since the report.
        assert!(stalled_drains(&list, &mut logged_at, now + DRAIN_STALL / 2).is_empty());
        assert_eq!(
            stalled_drains(&list, &mut logged_at, now + DRAIN_STALL).len(),
            2
        );
        // Nothing past the stall: nothing reported, the throttle untouched.
        let mut fresh = None;
        assert!(stalled_drains(&list[..1], &mut fresh, now).is_empty());
        assert_eq!(fresh, None);
    }

    #[test]
    fn unsafe_retirement_timeout_is_disabled_by_default_and_parses_positive_seconds() {
        assert_eq!(parse_unsafe_retirement_timeout(None), None);
        assert_eq!(parse_unsafe_retirement_timeout(Some("")), None);
        assert_eq!(parse_unsafe_retirement_timeout(Some("   ")), None);
        assert_eq!(parse_unsafe_retirement_timeout(Some("0")), None);
        assert_eq!(parse_unsafe_retirement_timeout(Some("-10")), None);
        assert_eq!(parse_unsafe_retirement_timeout(Some("abc")), None);
        assert_eq!(
            parse_unsafe_retirement_timeout(Some("300")),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_unsafe_retirement_timeout(Some(" 180 ")),
            Some(Duration::from_secs(180))
        );
    }
}
