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

//! Pulling a complete decode landing before its first decode. Each replica
//! replays its leader's bounded peer inbox and clock, and gathers its shards'
//! real allocation and transfer completions. The native scheduler alone grants
//! the claim, allocates the target blocks, and enables the first decode.

mod migration;
mod peer_retirement;
mod preparation;

/// Required control-envelope version for native peer retirement barriers.
pub const CONTROL_VERSION: u16 = 3;

use preparation::{Action, ActionKind, CloseReason, DescriptionDecision, PreparationBook};

use migration::{Failure, Milestone, Phase};
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{DefaultHasher, Hash, Hasher},
    sync::mpsc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use ts_pd::ready::{
    ControlMessageIdentity, ControlMessageKind, ControlNodeIdentity, ControlOperationIdentity,
    HandoffId, ReadyResume, ReadyShard, ReadyTransport, WriteReceipt,
};
use ts_scheduler::{ForwardEvent, ForwardEventKind, ReadyKey, ReadySupply, Scheduler};
use ts_wire::{
    EngineRequest, PreparationLeaseId, PreparationNoAllocation, PreparationQuiescent,
    PreparationRetiredProof, ReadyClaim, ReadyNotice, StrOrList, TokenizedGenerateReqInput,
};

use crate::{
    event_loop::{DataPlane, DataPlaneError, Frontend, LoopError, Ranks},
    ingress::{self, Admission, Admitted, IngressLimits},
    output::{Committed, OutputProcessor, StreamedOutput},
    relay,
};

/// Peer network addresses are the existing PD rank-zero endpoints.
pub type Address = (String, u16);

type ImportFence = Result<mpsc::Receiver<Result<(), String>>, DataPlaneError>;

/// Bounds and deployment identity agreed at startup by every shard.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Settings {
    /// Fresh replica incarnation shared by its model ranks.
    pub instance_id: String,
    /// Digest of portable state, weights, tokenizer, protocol and pool policy.
    pub compatibility_id: String,
    /// All rank-zero endpoints in this pool, including this replica.
    pub peers: Vec<Address>,
    /// Replica leaders in this deployment, including this replica.
    pub local_peers: Vec<Address>,
    /// Lead time for offers to sibling replicas. Zero opens every offer immediately.
    pub local_preference_ms: u64,
    /// Native execution limit B.
    pub execution_slots: usize,
    /// Native resident limit B plus the extra decode slots.
    pub resident_slots: usize,
    /// Time since a local P bootstrap after which new peer pulls stop.
    pub idle_timeout_s: u64,
    /// Per-direction, per-replica share of the pool transfer budget.
    pub max_transfer_bytes: u64,
    /// Native D-to-D task reservations per rank, including unretired writes.
    pub max_write_tasks: usize,
    /// Maximum number of per-attempt control records on this replica.
    pub max_pending_requests: usize,
    /// Maximum aggregate size of retained request control data.
    pub max_pending_bytes: usize,
    /// Maximum admission identities retained through execution deadline plus retirement tail.
    pub max_admission_sessions: usize,
    /// Maximum total RID and nonce payload bytes in admission history.
    pub max_admission_session_bytes: usize,
    /// Maximum frontend messages queued behind the socket write in flight.
    pub max_output_messages: usize,
    /// Largest interval allowed between submission and the original frontend deadline.
    pub request_timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Node {
    instance: String,
    address: Address,
    replica_ranks: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct Offer {
    rid: String,
    generation: u64,
    admission: u64,
    ready_generation: u64,
}

#[derive(Debug, Serialize, Deserialize)]
enum Message {
    Peer(peer_retirement::Control),
    Probe {
        epoch: u64,
    },
    Available {
        epoch: u64,
        offer: Offer,
    },
    Describe {
        epoch: u64,
        offer: Offer,
    },
    Description {
        lease: PreparationLeaseId,
        epoch: u64,
        offer: Offer,
        resume: ReadyResume,
        source: Vec<ReadyShard>,
    },
    Claim {
        lease: PreparationLeaseId,
        id: HandoffId,
        destination: Vec<ReadyShard>,
    },
    ClaimGranted(HandoffId),
    PreparationRevoke(PreparationLeaseId),
    PreparationReleased(PreparationRetiredProof),
    PreparationConfirmed(PreparationLeaseId),
    // False also proves that no member still has a write for this reservation.
    Copied {
        id: HandoffId,
        success: bool,
    },
    Accepted(HandoffId),
    Released(HandoffId),
    Cancel(HandoffId),
}

impl Message {
    fn diagnostic_identity(
        &self,
        sender: &Node,
        recipient: Option<&str>,
        payload: &[u8],
    ) -> ControlMessageIdentity {
        let kind = match self {
            Self::Peer(control) => match control {
                peer_retirement::Control::Draining => ControlMessageKind::PeerDraining,
                peer_retirement::Control::Quiescent => ControlMessageKind::PeerQuiescent,
                peer_retirement::Control::Closing => ControlMessageKind::PeerClosing,
                peer_retirement::Control::Closed => ControlMessageKind::PeerClosed,
                peer_retirement::Control::NeedsCleanup => ControlMessageKind::PeerNeedsCleanup,
                peer_retirement::Control::Challenge(_) => ControlMessageKind::PeerChallenge,
                peer_retirement::Control::Present(_) => ControlMessageKind::PeerPresent,
            },
            Self::Probe { .. } => ControlMessageKind::Probe,
            Self::Available { .. } => ControlMessageKind::Available,
            Self::Describe { .. } => ControlMessageKind::Describe,
            Self::Description { .. } => ControlMessageKind::Description,
            Self::Claim { .. } => ControlMessageKind::Claim,
            Self::Copied { .. } => ControlMessageKind::Copied,
            Self::Accepted(_) => ControlMessageKind::Accepted,
            Self::Released(_) => ControlMessageKind::Released,
            Self::Cancel(_) => ControlMessageKind::Cancel,
            Self::ClaimGranted(_) => ControlMessageKind::ClaimGranted,
            Self::PreparationRevoke(_) => ControlMessageKind::PreparationRevoke,
            Self::PreparationReleased(_) => ControlMessageKind::PreparationReleased,
            Self::PreparationConfirmed(_) => ControlMessageKind::PreparationConfirmed,
        };
        let operation = match self {
            Self::Peer(control) => ControlOperationIdentity::PeerLifecycle {
                challenge: match control {
                    peer_retirement::Control::Challenge(value)
                    | peer_retirement::Control::Present(value) => Some(*value),
                    _ => None,
                },
            },
            Self::Probe { epoch } => ControlOperationIdentity::Query { epoch: *epoch },
            Self::Available { epoch, offer }
            | Self::Describe { epoch, offer }
            | Self::Description { epoch, offer, .. } => ControlOperationIdentity::Offer {
                epoch: *epoch,
                rid: offer.rid.clone(),
                request_generation: offer.generation,
                residency_id: offer.admission,
                ready_generation: offer.ready_generation,
            },
            Self::Claim { id, .. }
            | Self::Copied { id, .. }
            | Self::Accepted(id)
            | Self::Released(id)
            | Self::Cancel(id)
            | Self::ClaimGranted(id) => ControlOperationIdentity::Handoff(id.clone()),
            Self::PreparationRevoke(lease)
            | Self::PreparationConfirmed(lease)
            | Self::PreparationReleased(PreparationRetiredProof { lease, .. }) => {
                ControlOperationIdentity::Preparation {
                    epoch: lease.query_epoch,
                    rid: lease.rid.clone(),
                    request_generation: lease.request_generation,
                    residency_id: lease.residency_id,
                    ready_generation: lease.ready_generation,
                    landing_id: lease.landing_id.clone(),
                    target_id: lease.target_id.clone(),
                    deadline_unix_ms: lease.deadline_unix_ms,
                }
            }
        };
        ControlMessageIdentity::new(
            kind,
            ControlNodeIdentity {
                instance: sender.instance.clone(),
                host: sender.address.0.clone(),
                port: sender.address.1,
            },
            recipient.map(str::to_owned),
            operation,
            payload,
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Envelope {
    version: u16,
    compatibility: String,
    sender: Node,
    recipient: Option<String>,
    message: Message,
    // An older peer can still process Cancel without its new classification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    failure: Option<Failure>,
}

#[derive(Serialize, Deserialize)]
struct Report {
    pending_control: Vec<Address>,
    peer_send_results: Vec<(peer_retirement::Action, Result<(), String>)>,
    // Free capacity is the minimum across shards. Reservations and pressure
    // use the maximum so a replica never offers space a member cannot supply.
    supply: [usize; 6],
    candidates_digest: u64,
    now_ms: u64,
    elapsed_ms: u64,
    address: Address,
    inbox: Vec<Vec<u8>>,
    slots: Vec<(String, i32, ReadyShard)>,
    writes: Vec<WriteReceipt>,
    write_capacity: (usize, usize),
    fenced: Vec<(String, u64, bool)>,
}

struct Local {
    input: Vec<u8>,
    admission: Option<u64>,
    retirement_nonce: Option<String>,
    generation: u64,
    deadline: u64,
    reply_route: String,
    claim: Option<HandoffId>,
    // Only set for a claim whose executor is a different replica.
    consumer: Option<Node>,
    failure: Option<Failure>,
    failure_reported: bool,
    receipts: BTreeMap<usize, bool>,
    unretired: BTreeSet<usize>,
    declined: BTreeSet<String>,
    offers_closed: bool,
    // One monotonic offer window per native Ready generation.
    offer_window: Option<OfferWindow>,
    fenced: BTreeSet<usize>,
    bootstrap_token: Option<i32>,
    accepted: bool,
    cancelled: bool,
    bytes: u64,
}

struct OfferWindow {
    generation: u64,
    external_after_ms: u64,
}

impl Local {
    fn observe_ready(&mut self, generation: u64, elapsed: u64, preference_ms: u64) {
        if self
            .offer_window
            .as_ref()
            .is_none_or(|window| window.generation != generation)
        {
            self.offer_window = Some(OfferWindow {
                generation,
                external_after_ms: elapsed.saturating_add(preference_ms),
            });
        }
    }

    fn can_offer(&self, offer: &Offer, sibling: bool, elapsed: u64) -> bool {
        !self.offers_closed
            && self.claim.is_none()
            && self.offer_window.as_ref().is_some_and(|window| {
                window.generation == offer.ready_generation
                    && (sibling || elapsed >= window.external_after_ms)
            })
    }
}

#[derive(PartialEq, Eq, Debug)]
enum ImportStage {
    // The ordinary grammar/admission queue owns preparation before any KV grant.
    Preparing,
    Reserving,
    ClaimSent,
    Fencing,
    Imported,
    Accepted,
}

impl ImportStage {
    fn phase(&self) -> Phase {
        match self {
            Self::Preparing | Self::Reserving | Self::ClaimSent => Phase::Transfer,
            Self::Fencing => Phase::Import,
            Self::Imported => Phase::Acceptance,
            Self::Accepted => Phase::Decode,
        }
    }
}

struct Import {
    id: HandoffId,
    lease: PreparationLeaseId,
    original_retirement_nonce: Option<String>,
    granted: bool,
    source: Node,
    stage: ImportStage,
    resume: ReadyResume,
    reply_route: String,
    deadline: u64,
    slots: BTreeMap<usize, ReadyShard>,
    allocated: BTreeSet<usize>,
    // The encoded continuation and every retained source/target shard layout.
    control_bytes: usize,
    source_shards: Vec<ReadyShard>,
    fenced: BTreeSet<usize>,
    retry_after: u64,
    transfer_bytes: u64,
    slot_index: Option<i32>,
    cancelled: bool,
    failure: Option<Failure>,
    // A matching receipt for ALL source ranks. Timeout alone never sets this.
    writes_retired: bool,
}

// This receipt survives normal executor completion. It holds no KV or native grant.
struct AcceptedReply {
    id: HandoffId,
    source: Node,
    retry_after: u64,
    deadline: u64,
    control_bytes: usize,
}

const QUERY_REPLY_WAIT_MS: u64 = 300;

#[derive(Clone, Copy)]
enum ReplyWindow {
    AwaitingClock,
    WaitingUntil(u64),
    RetryScheduled,
}

/// A single in-flight query, including the peer and candidate whose description
/// is awaited. The epoch changes on completion, idle expiry and manual pause.
struct Query {
    epoch: u64,
    // Armed by the first shared round clock known to follow the send.
    window: ReplyWindow,
    asked: Vec<Address>,
    selected: Option<(Node, Offer)>,
}

/// Replica-local control records; the scheduler and transfer peer retain the actual resources.
pub struct Coordinator {
    settings: Settings,
    start: Instant,
    local: BTreeMap<String, Local>,
    imports: BTreeMap<String, Import>,
    accepted_replies: BTreeMap<String, AcceptedReply>,
    // Pending frontend handshakes, fed in the rank-identical frontend relay.
    acknowledgements: Vec<ReadyClaim>,
    last_bootstrap: Option<u64>,
    activity: bool,
    manual_pause: bool,
    service_paused: bool,
    draining: bool,
    frontend_failed: bool,
    cancel_pd: Vec<String>,
    epoch: u64,
    cursor: usize,
    query: Option<Query>,
    probe_after: u64,
    backoff_ms: u64,
    // Immediate submission failures join the next rank receipt agreement.
    failures: Vec<WriteReceipt>,
    write_tasks_reserved: usize,
    write_shards: usize,
    request_bytes: usize,
    last_clock: u64,
    fences: BTreeMap<(String, u64), ImportFence>,
    preparations: PreparationBook,
    preparation_actions: Vec<Action>,
    preparation_error: Option<String>,
    retirement_enrollments: Vec<crate::retirement::Enrollment>,
    retirement_upgrades: Vec<crate::retirement::Enrollment>,
    peer_lifecycle: peer_retirement::Peers,
    peer_sends: Vec<PeerSend>,
}

struct PeerSend {
    action: peer_retirement::Action,
    ticket: ts_pd::ready::ControlSendTicket,
}

fn replica_ranks(ranks: &Ranks) -> Result<Vec<u32>, LoopError> {
    let mut roster = ranks
        .replica
        .ranks()
        .iter()
        .map(|rank| u32::try_from(*rank).map_err(|_| protocol("Ready rank exceeds u32")))
        .collect::<Result<Vec<_>, _>>()?;
    roster.sort_unstable();
    Ok(roster)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX)
}

impl Coordinator {
    /// Validate all replicated startup inputs, including the transport's availability.
    pub fn start(
        settings: Settings,
        ranks: &mut Ranks,
        endpoint: Option<Address>,
    ) -> Result<Self, String> {
        let available = endpoint.is_some();
        let report = serde_json::to_vec(&(&settings, available)).map_err(|e| e.to_string())?;
        let all = ranks
            .mesh
            .all_gather(&ranks.replica, &report)
            .map_err(|e| e.to_string())?;
        if !all.iter().all(|r| r == &report)
            || !available
            || settings.instance_id.is_empty()
            || settings.compatibility_id.is_empty()
            || settings
                .idle_timeout_s
                .checked_mul(1000)
                .filter(|&x| x > 0)
                .is_none()
            || settings.execution_slots == 0
            || settings.resident_slots < settings.execution_slots
            || settings.max_pending_requests == 0
            || settings.max_pending_bytes == 0
            || settings.max_admission_sessions == 0
            || settings.max_admission_session_bytes == 0
            || settings.max_transfer_bytes == 0
            || !(1..=4096).contains(&settings.max_write_tasks)
            || settings.request_timeout_ms == 0
            || settings.peers.len() > 256
            || settings.peers.iter().any(|(h, p)| h.is_empty() || *p == 0)
        {
            return Err("Decode Ready requires identical, bounded settings and a capable PD transport on every rank".into());
        }
        let addresses = ranks
            .mesh
            .all_gather(
                &ranks.replica,
                &serde_json::to_vec(&endpoint).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        let leader: Address = serde_json::from_slice(&addresses[0]).map_err(|e| e.to_string())?;
        let local_peers: BTreeSet<_> = settings.local_peers.iter().collect();
        if settings.local_preference_ms > 1000
            || !local_peers.contains(&leader)
            || local_peers.len() != settings.local_peers.len()
            || local_peers.iter().any(|p| !settings.peers.contains(p))
        {
            return Err("Decode Ready local_peers must be unique pool members including this leader, with local_preference_ms in 0..=1000".into());
        }
        if !settings.peers.contains(&leader) {
            return Err(format!(
                "Decode Ready roster omits this replica's advertised leader {}:{}",
                leader.0, leader.1
            ));
        }
        let clocks = ranks
            .mesh
            .all_gather(&ranks.replica, &unix_ms().to_le_bytes())
            .map_err(|e| e.to_string())?;
        let startup_clock = u64::from_le_bytes(
            clocks[0]
                .as_slice()
                .try_into()
                .map_err(|_| "invalid Ready clock")?,
        );
        let replica_ranks = replica_ranks(ranks).map_err(|error| error.to_string())?;
        let peer_lifecycle = peer_retirement::Peers::new(
            settings
                .peers
                .iter()
                .filter(|address| *address != &leader)
                .cloned()
                .collect(),
        );
        let preparations = PreparationBook::new(
            Node {
                instance: settings.instance_id.clone(),
                address: leader,
                replica_ranks: replica_ranks.clone(),
            },
            replica_ranks,
        )
        .map_err(str::to_owned)?;
        Ok(Self {
            settings,
            start: Instant::now(),
            local: BTreeMap::new(),
            imports: BTreeMap::new(),
            accepted_replies: BTreeMap::new(),
            acknowledgements: Vec::new(),
            last_bootstrap: None,
            activity: false,
            manual_pause: false,
            service_paused: false,
            draining: false,
            frontend_failed: false,
            cancel_pd: Vec::new(),
            epoch: 0,
            cursor: 0,
            query: None,
            probe_after: 0,
            backoff_ms: 10,
            failures: Vec::new(),
            write_tasks_reserved: 0,
            write_shards: ranks.replica.size(),
            request_bytes: 0,
            last_clock: startup_clock,
            fences: BTreeMap::new(),
            preparations,
            preparation_actions: Vec::new(),
            preparation_error: None,
            retirement_enrollments: Vec::new(),
            retirement_upgrades: Vec::new(),
            peer_lifecycle,
            peer_sends: Vec::new(),
        })
    }

    /// Cancel the exact attempts held here once the only result route fails.
    /// The ordinary replica relay gives all ranks the same cancellation order.
    pub(crate) fn frontend_failure(&mut self) -> Vec<EngineRequest> {
        if std::mem::replace(&mut self.frontend_failed, true) {
            return Vec::new();
        }
        self.local
            .iter()
            .map(|(rid, local)| ts_wire::ReadyCancel {
                rid: rid.clone(),
                request_generation: local.generation,
                claim: local.claim.as_ref().map(wire),
            })
            .chain(
                self.imports
                    .iter()
                    .map(|(rid, import)| ts_wire::ReadyCancel {
                        rid: rid.clone(),
                        request_generation: import.id.request_generation,
                        claim: Some(wire(&import.id)),
                    }),
            )
            .map(|cancel| EngineRequest::ReadyCancel(Box::new(cancel)))
            .collect()
    }

    pub(crate) fn begin_drain(&mut self) {
        self.draining = true;
        self.query = None;
        self.peer_lifecycle.begin_drain();
    }

    pub(crate) fn draining(&self) -> bool {
        self.draining
    }

    pub(crate) fn take_pd_cancellations(&mut self) -> Vec<String> {
        std::mem::take(&mut self.cancel_pd)
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.resources_idle() && self.peer_lifecycle.is_idle()
    }

    /// A local pause waits for actual owners. Already-proven retirement
    /// certificates may continue awaiting peer confirmation on the CPU.
    pub(crate) fn physical_idle(&self) -> bool {
        self.local.is_empty()
            && self.imports.is_empty()
            && self.accepted_replies.is_empty()
            && self.preparations.physical_idle()
            && self.fences.is_empty()
    }

    fn resources_idle(&self) -> bool {
        self.local.is_empty()
            && self.imports.is_empty()
            && self.accepted_replies.is_empty()
            && self.preparations.is_idle()
            && self.preparation_actions.is_empty()
            && self.fences.is_empty()
    }

    fn peer_resources_idle(&self, peer: &Node) -> bool {
        self.fences.is_empty()
            && !self
                .local
                .values()
                .any(|local| local.consumer.as_ref() == Some(peer))
            && !self.imports.values().any(|import| import.source == *peer)
            && !self
                .accepted_replies
                .values()
                .any(|reply| reply.source == *peer)
            && !self.preparations.peer_pending(peer)
            && !self
                .preparation_actions
                .iter()
                .any(|action| action.to == *peer)
    }

    fn send_peer_control<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        net: &Messenger,
        action: peer_retirement::Action,
        elapsed_ms: u64,
    ) -> Result<(), LoopError> {
        let sent = net.send_peer(round, &action);
        if !round.votes(sent.is_ok())? {
            self.peer_lifecycle.enqueue_failed(elapsed_ms, &action);
        } else if let Ok(Some(ticket)) = sent {
            self.peer_sends.push(PeerSend { action, ticket });
        }
        Ok(())
    }

    fn take_peer_send_results(&mut self) -> Vec<(peer_retirement::Action, Result<(), String>)> {
        let mut results = Vec::new();
        for sent in std::mem::take(&mut self.peer_sends) {
            match sent.ticket.try_result() {
                Some(result) => results.push((sent.action, result)),
                None => self.peer_sends.push(sent),
            }
        }
        results
    }

    fn progress_peer_retirement<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        net: &Messenger,
        pending: BTreeSet<Address>,
        elapsed_ms: u64,
    ) -> Result<(), LoopError> {
        if !self.peer_lifecycle.needs_progress() {
            if !round.votes(!net.queued_any.get())? {
                self.peer_lifecycle.note_outgoing();
            }
            return Ok(());
        }
        // A cleanup receiver is rank-local. Every rank votes for every known
        // peer before any phase may conditionally enter another collective.
        let peers: Vec<_> = self.peer_lifecycle.nodes().cloned().collect();
        let mut idle = BTreeSet::new();
        for peer in peers {
            if round.votes(self.peer_resources_idle(&peer))? {
                idle.insert(peer.address);
            }
        }
        let own_idle = round.votes(self.resources_idle())?;
        let actions = self
            .peer_lifecycle
            .poll(elapsed_ms, own_idle, &idle, pending)
            .map_err(protocol)?;
        for action in actions {
            self.send_peer_control(round, net, action, elapsed_ms)?;
        }
        if !round.votes(!net.queued_any.get())? {
            self.peer_lifecycle.note_outgoing();
        }
        Ok(())
    }

    fn record_count(&self) -> usize {
        self.preparations.record_count()
            + self.local.len()
            + self.imports.len()
            + self
                .accepted_replies
                .keys()
                .filter(|rid| !self.imports.contains_key(*rid))
                .count()
    }
    pub(crate) fn tracks(&self, rid: &str) -> bool {
        self.local.contains_key(rid)
    }
    pub(crate) fn imported(&self, rid: &str) -> bool {
        self.imports.contains_key(rid)
    }

    /// Native write uncertainty is replicated by the existing receipt agreement.
    /// A cancelled target grant remains uncertain until its source proves retirement.
    fn unretired_transfers(&self) -> usize {
        self.local
            .values()
            .map(|local| {
                if local.consumer.is_some() && local.cancelled {
                    self.write_shards.saturating_sub(local.receipts.len())
                } else {
                    local.unretired.len()
                }
            })
            .sum::<usize>()
            + self
                .imports
                .values()
                .filter(|import| {
                    import.cancelled
                        && import.stage == ImportStage::ClaimSent
                        && !import.writes_retired
                })
                .count()
    }

    pub(crate) fn load_health(&self) -> (u64, u64, u64) {
        (
            self.settings.max_write_tasks as u64,
            self.write_tasks_reserved as u64,
            self.unretired_transfers() as u64,
        )
    }

    fn accepts_new_transfers(&self) -> bool {
        self.unretired_transfers() == 0
    }

    /// Remote grants held at the source, native import preparations and accepted
    /// local execution owners. The last count includes accepted work waiting for B.
    pub(crate) fn load_counts(&self) -> (u64, u64, u64) {
        let source = self.local.values().filter(|l| l.consumer.is_some()).count();
        let imported = self
            .imports
            .values()
            .filter(|i| i.stage == ImportStage::Accepted)
            .count();
        let local = self
            .local
            .values()
            .filter(|l| l.consumer.is_none() && l.accepted)
            .count();
        (
            source as u64,
            (self.imports.len() - imported) as u64,
            (local + imported) as u64,
        )
    }

    /// The executor owns completion even after the landing record has retired. A
    /// silent frontend cancellation has no final output row, but still releases
    /// this exact accepted import. Unclaimed reservations do not produce events.
    pub(crate) fn executor_finishes(
        &self,
        released: &[String],
        outputs: &[StreamedOutput],
    ) -> Vec<ReadyNotice> {
        if self.imports.is_empty() || released.is_empty() {
            return Vec::new();
        }
        let mut ended: BTreeMap<_, _> = released
            .iter()
            .filter_map(|rid| {
                let import = self
                    .imports
                    .get(rid)
                    .filter(|i| i.stage == ImportStage::Accepted)?;
                Some((rid.as_str(), (import, None)))
            })
            .collect();
        if ended.is_empty() {
            return Vec::new();
        }
        for output in outputs {
            let Some(reason) = output.finish_reason else {
                continue;
            };
            let Some((import, finish)) = ended.get_mut(output.rid.as_str()) else {
                continue;
            };
            if output.ready_output.as_ref().and_then(|o| o.claim.as_ref())
                == Some(&wire(&import.id))
            {
                *finish = Some(reason);
            }
        }
        ended
            .into_values()
            .map(|(import, finish)| {
                let outcome = match finish {
                    Some("length" | "stop") => Ok(()),
                    Some(_) => Err(import
                        .failure
                        .unwrap_or_else(|| Failure::failed(Phase::Decode))),
                    None => Err(import
                        .failure
                        .unwrap_or_else(|| Failure::cancelled(Phase::Decode))),
                };
                Milestone::Finished(outcome).notice(
                    &import.id,
                    &import.reply_route,
                    "Migration",
                    &self.settings.instance_id,
                    import.original_retirement_nonce.as_deref(),
                )
            })
            .collect()
    }

    pub(crate) fn retiring_import(&self, rid: &str) -> Option<u64> {
        self.imports
            .get(rid)
            .filter(|i| i.cancelled)
            .map(|i| i.id.reservation_id)
    }

    /// Validate the imported prefix before allocating KV or claiming its source.
    /// This matcher is disposable: the installed matcher still advances only in
    /// ordinary remote-prefill completion, after the copied KV becomes visible.
    pub(crate) fn validate_grammar_bootstrap(
        &self,
        rid: &str,
        grammar: &ts_grammar::CompiledGrammar,
    ) -> Result<(), String> {
        let Some(import) = self.imports.get(rid) else {
            return Ok(());
        };
        let mut matcher = crate::grammar::Grammars::matcher(grammar)?;
        if !matcher.accept_token(import.resume.bootstrap_token) {
            return Err("Decode Ready bootstrap token violates the request grammar".into());
        }
        Ok(())
    }

    /// Only an accepted executor owns the request's client result. In
    /// particular, a target's grammar failure must leave the source live.
    pub(crate) fn owns_output(&self, rid: &str) -> bool {
        self.imports
            .get(rid)
            .is_none_or(|i| i.stage == ImportStage::Accepted)
    }

    pub(crate) fn matches_cancel(&self, cancel: &ts_wire::ReadyCancel) -> bool {
        if let Some(import) = self.imports.get(&cancel.rid) {
            return cancel.request_generation == import.id.request_generation
                && cancel.claim.as_ref() == Some(&wire(&import.id));
        }
        self.local.get(&cancel.rid).is_some_and(|local| {
            local.generation == cancel.request_generation
                && cancel
                    .claim
                    .as_ref()
                    .is_none_or(|key| local.claim.as_ref().is_some_and(|id| wire(id) == *key))
        })
    }

    pub(crate) fn acknowledge(&mut self, claim: ReadyClaim) {
        let local = &self.local;
        let imports = &self.imports;
        let waiting = |claim: &ReadyClaim| {
            if let Some(import) = imports.get(&claim.rid) {
                import.stage == ImportStage::Imported
                    && !import.cancelled
                    && wire(&import.id) == *claim
            } else {
                local.get(&claim.rid).is_some_and(|local| {
                    local.consumer.is_none()
                        && !local.accepted
                        && !local.cancelled
                        && local.claim.as_ref().is_some_and(|id| wire(id) == *claim)
                })
            }
        };
        // Only live owners may consume bounded ACK storage. A delayed old ACK
        // must not evict a current binding in the same native input batch.
        self.acknowledgements.retain(&waiting);
        if waiting(&claim)
            && self.acknowledgements.len() < self.settings.max_pending_requests
            && !self.acknowledgements.contains(&claim)
        {
            self.acknowledgements.push(claim);
        }
    }

    // Called only for the native destination allocation, once per newly bound local landing.
    pub(crate) fn bootstrap(&mut self, rids: &[String]) {
        self.activity |= rids.iter().any(|r| self.local.contains_key(r));
    }

    pub(crate) fn pause_peer_consumption(&mut self, paused: bool) {
        self.manual_pause = paused;
        if paused {
            self.query = None;
        }
    }
    pub(crate) fn set_service_paused(&mut self, value: bool) {
        if self.service_paused != value {
            self.service_paused = value;
            self.query = None;
        }
    }

    pub(crate) fn observe_ingress_clock(&mut self, now: u64) {
        self.last_clock = self.last_clock.max(now);
    }

    pub(crate) fn session_has_resources(&self, rid: &str) -> bool {
        self.local.contains_key(rid)
            || self.imports.contains_key(rid)
            || self.accepted_replies.contains_key(rid)
            || self.fences.keys().any(|(id, _)| id == rid)
            || self.preparations.has_request_resources(rid)
    }

    pub(crate) fn track_input(
        &mut self,
        request: &TokenizedGenerateReqInput,
    ) -> Result<(), (u16, String)> {
        if self.draining {
            return Err((503, "Decode Ready replica is draining".into()));
        }
        if !self.accepts_new_transfers() {
            return Err((
                503,
                "Decode Ready transport retirement is unconfirmed".into(),
            ));
        }
        let (rid, generation, deadline, reply_route) = metadata(request).map_err(|s| (400, s))?;
        if self.local.contains_key(rid)
            || self.imports.contains_key(rid)
            || self.accepted_replies.contains_key(rid)
        {
            return Err((409, "Decode Ready request id is already held".into()));
        }
        if self.last_clock > 0
            && (deadline <= self.last_clock
                || deadline - self.last_clock > self.settings.request_timeout_ms)
        {
            return Err((
                400,
                "Decode Ready deadline expired or exceeds the configured limit".into(),
            ));
        }
        let input = relay::encode(false, &[EngineRequest::Add(Box::new(request.clone()))]);
        // One description has to fit the bounded JSON peer frame (decimal-encoded bytes).
        if input.len() > 1 << 20
            || self.record_count() >= self.settings.max_pending_requests
            || input.len()
                > self
                    .settings
                    .max_pending_bytes
                    .saturating_sub(self.request_bytes)
        {
            return Err((
                429,
                "Decode Ready ingress control capacity exhausted".into(),
            ));
        }
        self.request_bytes += input.len();
        self.local.insert(
            rid.to_owned(),
            Local {
                input,
                admission: None,
                retirement_nonce: request.retirement_nonce.clone(),
                generation,
                deadline,
                reply_route: reply_route.to_owned(),
                claim: None,
                consumer: None,
                failure: None,
                failure_reported: false,
                receipts: BTreeMap::new(),
                unretired: BTreeSet::new(),
                declined: BTreeSet::new(),
                offers_closed: false,
                offer_window: None,
                fenced: BTreeSet::new(),
                bootstrap_token: None,
                accepted: false,
                cancelled: false,
                bytes: 0,
            },
        );
        Ok(())
    }

    pub(crate) fn release(&mut self, rid: &str, transport: &mut dyn ReadyTransport) {
        if let Some(local) = self.local.remove(rid) {
            let reason = if local.cancelled || local.failure.is_some() {
                CloseReason::Cancelled
            } else {
                CloseReason::Completed
            };
            for admission in self.preparations.source_admissions(rid) {
                match self
                    .preparations
                    .close(rid, admission, reason, self.last_clock)
                {
                    Ok(actions) => self.preparation_actions.extend(actions),
                    Err(error) => self.preparation_error = Some(error.to_owned()),
                }
            }
            self.request_bytes -= local.input.len();
        }
        if let Some(import) = self.imports.remove(rid) {
            self.request_bytes -= import.control_bytes;
        }
        transport.forget_ready(rid);
    }

    pub(crate) fn instance_id(&self) -> &str {
        &self.settings.instance_id
    }

    pub(crate) fn retirement_claim(&self, rid: &str, admission: u64) -> Option<ReadyClaim> {
        self.local
            .get(rid)
            .and_then(|local| local.claim.as_ref())
            .filter(|id| id.residency_id == admission)
            .or_else(|| {
                self.imports
                    .get(rid)
                    .filter(|import| import.id.reservation_id == admission)
                    .map(|import| &import.id)
            })
            .map(wire)
    }

    pub(crate) fn take_retirement_enrollments(&mut self) -> Vec<crate::retirement::Enrollment> {
        std::mem::take(&mut self.retirement_enrollments)
    }

    pub(crate) fn take_retirement_upgrades(&mut self) -> Vec<crate::retirement::Enrollment> {
        std::mem::take(&mut self.retirement_upgrades)
    }

    pub(crate) fn request_retirement_pending(&self, rid: &str, admission: u64) -> bool {
        self.preparations.pending(rid, admission)
            || self
                .local
                .get(rid)
                .is_some_and(|local| local.admission == Some(admission))
            || self
                .imports
                .get(rid)
                .is_some_and(|import| import.id.reservation_id == admission)
            || self.fences.contains_key(&(rid.to_owned(), admission))
    }

    pub(crate) fn native_retired(&mut self, proof: crate::retirement::NativeRetirement) {
        match self.preparations.native_retired(&proof, self.last_clock) {
            Ok(actions) => self.preparation_actions.extend(actions),
            Err(error) => self.preparation_error = Some(error.to_owned()),
        }
    }

    pub(crate) fn take_retired_preparations(
        &mut self,
        rid: &str,
        admission: u64,
    ) -> Result<Vec<PreparationRetiredProof>, String> {
        self.preparations
            .take_source_proofs(rid, admission)
            .map_err(str::to_owned)
    }

    fn publish_preparations<D: DataPlane, F: Frontend>(
        &mut self,
        round: &Round<D, F>,
        net: &Messenger,
    ) {
        self.preparation_actions
            .extend(self.preparations.poll(self.last_clock));
        for action in std::mem::take(&mut self.preparation_actions) {
            let message = match action.kind {
                ActionKind::Revoke(lease) => Message::PreparationRevoke(lease),
                ActionKind::Released(proof) => Message::PreparationReleased(*proof),
                ActionKind::Confirmed(lease) => Message::PreparationConfirmed(lease),
            };
            net.reply(round, &action.to, message);
        }
    }

    /// Agree the same closed identity before certifying an unallocated lease.
    fn reject_preparation<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        peer: &Node,
        lease: PreparationLeaseId,
        quiescent: bool,
        now: u64,
    ) -> Result<(), LoopError> {
        let (revocation, actions) = self
            .preparations
            .revoke(peer, lease.clone(), now)
            .map_err(protocol)?;
        self.preparation_actions.extend(actions);
        // The leader's inbox is replicated, but the resulting lease plan is also
        // checked before any conditional collective or cancellation can diverge.
        let plan = serde_json::to_vec(&(
            &lease,
            revocation.admission,
            revocation.released,
            revocation.needs_no_allocation,
            revocation.needs_quiescent,
            self.preparations.closed_query_epoch(peer),
        ))
        .map_err(protocol)?;
        let plans = round.ranks.mesh.all_gather(&round.ranks.replica, &plan)?;
        if plans.iter().any(|value| value != &plan) {
            return Err(protocol(
                "preparation revocation plans differ across replica ranks",
            ));
        }
        if revocation.released {
            return Ok(());
        }
        if let Some(admission) = revocation.admission {
            if let Some(import) = self
                .imports
                .get_mut(&lease.rid)
                .filter(|import| import.lease == lease && import.id.reservation_id == admission)
            {
                import.cancelled = true;
                import
                    .failure
                    .get_or_insert(Failure::cancelled(import.stage.phase()));
                round.outputs.mark_abort(&lease.rid, false);
            }
            return Ok(());
        }
        if !round.votes(revocation.needs_no_allocation || revocation.needs_quiescent)? {
            return Err(protocol("preparation sealing differs across replica ranks"));
        }
        let action = if quiescent || revocation.needs_quiescent {
            self.preparations
                .quiescent(
                    peer,
                    &lease,
                    PreparationQuiescent {
                        observer_id: self.settings.instance_id.clone(),
                        replica_ranks: replica_ranks(round.ranks)?,
                        closed_query_epoch: self.preparations.closed_query_epoch(peer),
                        remaining: Default::default(),
                        observed_at_unix_ms: now,
                    },
                    now,
                )
                .map_err(protocol)?
        } else {
            self.preparations
                .no_allocation(
                    peer,
                    &lease,
                    PreparationNoAllocation {
                        observer_id: self.settings.instance_id.clone(),
                        replica_ranks: replica_ranks(round.ranks)?,
                        observed_at_unix_ms: now,
                    },
                    now,
                )
                .map_err(protocol)?
        };
        self.preparation_actions.push(action);
        Ok(())
    }

    fn pull_enabled(&self, elapsed: u64) -> bool {
        !self.draining
            && self.accepts_new_transfers()
            && !self.service_paused
            && !self.manual_pause
            && self
                .last_bootstrap
                .is_some_and(|t| elapsed.saturating_sub(t) < self.settings.idle_timeout_s * 1000)
    }

    fn deficit(&self, supply: &ReadySupply, unclaimed: usize) -> usize {
        if supply.imports_paused {
            return 0;
        }
        // Native preparing_local includes submitted imports even before allocation.
        supply
            .free_execution
            .saturating_sub(supply.accepted_waiting)
            .saturating_sub(supply.preparing_local)
            .saturating_sub(supply.preparing_cancelled)
            .saturating_sub(unclaimed)
            .min((self.settings.execution_slots / 2).saturating_sub(self.imports.len()))
            .min(supply.free_resident)
    }
}

fn metadata(request: &TokenizedGenerateReqInput) -> Result<(&str, u64, u64, &str), String> {
    let params = &request.sampling_params;
    if params.max_new_tokens.is_none()
        || request.multimodal_inputs.is_some()
        || request.input_embeds.is_some()
        || request.input_extra_infos.is_some()
        || request.input_multi_ids.is_some()
        || request.session_params.is_some()
        || request.custom_logit_processor.is_some()
        || request.return_logprob
        || params.logprobs.is_some()
        || request.return_hidden_states
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
        || params.repetition_penalty != 1.0
        || params.thinking_budget.is_some()
        || params.custom_params.is_some()
    {
        return Err("Decode Ready supports text requests with an explicit finite output budget and portable sampling state".into());
    }
    match (
        &request.rid,
        request.ready_generation,
        request.ready_deadline_unix_ms,
        &request.ready_reply_route,
    ) {
        (Some(StrOrList::One(rid)), Some(generation), Some(deadline), Some(route))
            if !rid.is_empty()
                && generation > 0
                && deadline > 0
                && !route.is_empty()
                && route.len() <= 4096 =>
        {
            Ok((rid, generation, deadline, route))
        }
        _ => Err(
            "Decode Ready needs an attempt generation, deadline and final reply registration"
                .into(),
        ),
    }
}

fn native(id: &HandoffId, admission: u64) -> ReadyKey {
    ReadyKey {
        request_id: id.rid.clone(),
        admission_id: admission,
        claim_id: id.claim_id.clone(),
        executor_id: id.executor_id.clone(),
        reservation_id: id.reservation_id.to_string(),
    }
}

fn wire(id: &HandoffId) -> ReadyClaim {
    ReadyClaim {
        rid: id.rid.clone(),
        request_generation: id.request_generation,
        landing_id: id.landing_id.clone(),
        residency_id: id.residency_id,
        ready_generation: id.ready_generation,
        claim_id: id.claim_id.clone(),
        executor_id: id.executor_id.clone(),
        reservation_id: id.reservation_id,
    }
}

fn claim(offer: &Offer, source: &str, target: &str, reservation: u64) -> HandoffId {
    HandoffId {
        rid: offer.rid.clone(),
        request_generation: offer.generation,
        landing_id: source.into(),
        residency_id: offer.admission,
        ready_generation: offer.ready_generation,
        claim_id: format!("{target}/{reservation}"),
        executor_id: target.into(),
        reservation_id: reservation,
    }
}

fn notice(id: &HandoffId, kind: &str, route: &str, retirement_nonce: Option<&str>) -> ReadyNotice {
    ReadyNotice {
        claim: wire(id),
        kind: kind.into(),
        reply_route: route.into(),
        prefix_end_seq: 1,
        migration: None,
        producer_engine_index: None,
        retirement_nonce: retirement_nonce.map(str::to_owned),
    }
}

fn event(kind: ForwardEventKind, rid: &str, token: i32) -> ForwardEvent {
    ForwardEvent {
        kind,
        request_id: rid.into(),
        bootstrap_token: token,
        tokens: vec![],
        spec_candidate_ids: vec![],
        reserve_num_tokens: 0,
    }
}

/// The round borrows the same scheduler, output processor and device queue as ordinary PD.
pub(crate) struct Round<'a, D, F> {
    pub admission_sessions: &'a mut crate::admission_session::SessionBook,
    pub metrics: Option<&'a mut ts_metrics::EngineMetrics>,
    pub scheduler: &'a mut Scheduler,
    pub outputs: &'a mut OutputProcessor,
    pub device: &'a mut D,
    pub frontend: &'a mut F,
    pub transport: &'a mut dyn ReadyTransport,
    pub ranks: &'a mut Ranks,
    pub limits: &'a IngressLimits,
    pub completed: &'a mut Committed,
    pub admissions: &'a mut Vec<(Admission, ts_scheduler::AdmissionReservation)>,
}

impl<D: DataPlane, F: Frontend> Round<'_, D, F> {
    fn leader(&self) -> bool {
        self.ranks.replica.index() == 0
    }

    fn announce(
        &mut self,
        id: &HandoffId,
        kind: &str,
        route: &str,
        retirement_nonce: Option<&str>,
    ) {
        if self.leader() {
            self.frontend
                .ready(notice(id, kind, route, retirement_nonce));
        }
    }

    fn migration(
        &mut self,
        id: &HandoffId,
        route: &str,
        kind: &str,
        stage: Milestone,
        observer: &str,
        retirement_nonce: Option<&str>,
    ) {
        if self.leader() {
            self.frontend
                .ready(stage.notice(id, route, kind, observer, retirement_nonce));
        }
    }

    // A logical failure ends the frontend attempt once, independently of when
    // native writes retire and the source can actually release its storage.
    fn report_handoff_failure(
        &mut self,
        id: &HandoffId,
        route: &str,
        observer: &str,
        failure: Failure,
        reported: &mut bool,
        retirement_nonce: Option<&str>,
    ) {
        if !std::mem::replace(reported, true) {
            self.migration(
                id,
                route,
                "Failed",
                Milestone::HandoffFailed(failure),
                observer,
                retirement_nonce,
            );
        }
    }

    fn votes(&mut self, success: bool) -> Result<bool, LoopError> {
        let votes = self
            .ranks
            .mesh
            .all_gather(&self.ranks.replica, &[u8::from(success)])?;
        Ok(votes.iter().all(|v| v == &[1]))
    }

    fn shards(&mut self, rid: &str) -> Result<Option<Vec<ReadyShard>>, LoopError> {
        let local = serde_json::to_vec(&self.transport.landed_shard(rid)).map_err(protocol)?;
        let reports = self.ranks.mesh.all_gather(&self.ranks.replica, &local)?;
        reports
            .into_iter()
            .map(|r| serde_json::from_slice::<Option<ReadyShard>>(&r).map_err(protocol))
            .collect::<Result<Option<Vec<_>>, _>>()
    }

    fn fail(&mut self, rid: &str, reason: &str, code: u16) {
        self.outputs.fail_ready(rid, reason, code);
    }

    fn finish(&mut self, rid: &str) {
        let mut done = self.outputs.finish_remote_prefill_only(rid);
        self.completed.events.append(&mut done.events);
        self.completed.outputs.append(&mut done.outputs);
        self.completed.released.append(&mut done.released);
    }
}

fn protocol(error: impl std::fmt::Display) -> LoopError {
    LoopError::Control(format!("Decode Ready: {error}"))
}

struct Messenger<'a> {
    node: Node,
    compatibility: &'a str,
    queued_any: std::cell::Cell<bool>,
}

impl Messenger<'_> {
    fn send<D: DataPlane, F: Frontend>(
        &self,
        round: &Round<D, F>,
        to: &Address,
        instance: Option<&str>,
        message: Message,
    ) {
        self.send_with_failure(round, to, instance, message, None);
    }

    fn send_with_failure<D: DataPlane, F: Frontend>(
        &self,
        round: &Round<D, F>,
        to: &Address,
        instance: Option<&str>,
        message: Message,
        failure: Option<Failure>,
    ) -> bool {
        if !round.leader() {
            return true;
        }
        let envelope = Envelope {
            version: CONTROL_VERSION,
            compatibility: self.compatibility.into(),
            sender: self.node.clone(),
            recipient: instance.map(String::from),
            message,
            failure,
        };
        match serde_json::to_vec(&envelope)
            .map_err(|e| e.to_string())
            .and_then(|bytes| {
                let identity = envelope.message.diagnostic_identity(
                    &envelope.sender,
                    envelope.recipient.as_deref(),
                    &bytes,
                );
                round.transport.send_control(&to.0, to.1, bytes, identity)
            }) {
            Ok(()) => {
                self.queued_any.set(true);
                true
            }
            Err(error) => {
                tracing::warn!(%error,"Decode Ready control enqueue failed");
                false
            }
        }
    }

    fn send_peer<D: DataPlane, F: Frontend>(
        &self,
        round: &Round<D, F>,
        action: &peer_retirement::Action,
    ) -> Result<Option<ts_pd::ready::ControlSendTicket>, String> {
        if !round.leader() {
            return Ok(None);
        }
        let envelope = Envelope {
            version: CONTROL_VERSION,
            compatibility: self.compatibility.into(),
            sender: self.node.clone(),
            recipient: action.recipient.clone(),
            message: Message::Peer(action.control.clone()),
            failure: None,
        };
        let result = serde_json::to_vec(&envelope)
            .map_err(|error| error.to_string())
            .and_then(|bytes| {
                let identity = envelope.message.diagnostic_identity(
                    &envelope.sender,
                    envelope.recipient.as_deref(),
                    &bytes,
                );
                round.transport.send_control_tracked(
                    &action.address.0,
                    action.address.1,
                    bytes,
                    identity,
                )
            });
        match result {
            Ok(ticket) => {
                self.queued_any.set(true);
                Ok(Some(ticket))
            }
            Err(error) => {
                tracing::warn!(%error, peer_host=%action.address.0, peer_port=action.address.1,
                    "Decode Ready peer retirement enqueue failed");
                Err(error)
            }
        }
    }

    fn cancel<D: DataPlane, F: Frontend>(
        &self,
        round: &Round<D, F>,
        peer: &Node,
        id: HandoffId,
        failure: Failure,
    ) {
        self.send_with_failure(
            round,
            &peer.address,
            Some(&peer.instance),
            Message::Cancel(id),
            Some(failure),
        );
    }

    fn reply<D: DataPlane, F: Frontend>(&self, round: &Round<D, F>, peer: &Node, message: Message) {
        self.send(round, &peer.address, Some(&peer.instance), message);
    }
}

impl Coordinator {
    pub(crate) fn step<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
    ) -> Result<(), LoopError> {
        if let Some(error) = self.preparation_error.take() {
            return Err(protocol(error));
        }
        let mut writes = round.transport.poll_writes();
        writes.append(&mut self.failures);
        let mut fenced = Vec::new();
        self.fences.retain(|(rid, admission), fence| {
            let success = match fence {
                Ok(rx) => match rx.try_recv() {
                    Ok(result) => result.is_ok(),
                    Err(mpsc::TryRecvError::Empty) => return true,
                    Err(mpsc::TryRecvError::Disconnected) => false,
                },
                Err(_) => false,
            };
            fenced.push((rid.clone(), *admission, success));
            false
        });
        let candidates = round.scheduler.ready_candidates();
        let local_supply = round.scheduler.ready_supply();
        let mut digest = DefaultHasher::new();
        for c in &candidates {
            (&c.request_id, c.admission_id, c.ready_sequence).hash(&mut digest);
        }
        let candidates_digest = digest.finish();
        let peer_send_results = self.take_peer_send_results();
        let local = Report {
            pending_control: self
                .settings
                .peers
                .iter()
                .filter(|peer| {
                    round.transport.control_pending(&peer.0, peer.1)
                        || self
                            .peer_sends
                            .iter()
                            .any(|sent| sent.action.address == **peer)
                })
                .cloned()
                .collect(),
            peer_send_results,
            supply: [
                local_supply.free_execution,
                local_supply.free_resident,
                local_supply.accepted_waiting,
                local_supply.preparing_local,
                local_supply.preparing_cancelled,
                usize::from(local_supply.imports_paused),
            ],
            candidates_digest,
            fenced,
            now_ms: unix_ms(),
            elapsed_ms: self
                .start
                .elapsed()
                .as_millis()
                .try_into()
                .unwrap_or(u64::MAX),
            address: round.transport.control_address(),
            slots: round.transport.take_import_slots(),
            inbox: if round.leader() {
                round.transport.poll_control()
            } else {
                vec![]
            },
            writes,
            write_capacity: round.transport.write_capacity(),
        };
        let reports = if round.ranks.replica.size() == 1 {
            vec![local]
        } else {
            round
                .ranks
                .mesh
                .all_gather(
                    &round.ranks.replica,
                    &serde_json::to_vec(&local).map_err(protocol)?,
                )?
                .into_iter()
                .map(|r| serde_json::from_slice::<Report>(&r).map_err(protocol))
                .collect::<Result<Vec<_>, _>>()?
        };
        if reports
            .iter()
            .any(|r| r.candidates_digest != candidates_digest)
        {
            return Err(protocol(
                "native Ready publication order differs across mirrored schedulers",
            ));
        }
        if reports
            .iter()
            .any(|r| r.write_capacity.0 != self.settings.max_write_tasks)
        {
            return Err(protocol(
                "Decode Ready native task capacity differs from startup policy",
            ));
        }
        self.write_tasks_reserved = reports
            .iter()
            .map(|r| r.write_capacity.1)
            .max()
            .unwrap_or(0);
        let mut supply = local_supply;
        for report in &reports {
            let [execution, resident, waiting, preparing, cancelled, paused] = report.supply;
            supply.free_execution = supply.free_execution.min(execution);
            supply.free_resident = supply.free_resident.min(resident);
            supply.accepted_waiting = supply.accepted_waiting.max(waiting);
            supply.preparing_local = supply.preparing_local.max(preparing);
            supply.preparing_cancelled = supply.preparing_cancelled.max(cancelled);
            supply.imports_paused |= paused != 0;
        }
        let now = reports[0].now_ms;
        let pending_control = reports[0].pending_control.iter().cloned().collect();
        let elapsed = reports[0].elapsed_ms;
        for (action, result) in &reports[0].peer_send_results {
            if round.leader() {
                if let Err(error) = result {
                    tracing::warn!(%error, peer_host=%action.address.0, peer_port=action.address.1,
                        "Decode Ready peer retirement socket write failed");
                }
            }
            self.peer_lifecycle
                .io_result(elapsed, action, result.clone());
        }
        self.last_clock = self.last_clock.max(now);
        let now = self.last_clock;
        round
            .admission_sessions
            .advance_clock(now)
            .map_err(protocol)?;
        let fingerprint = self.settings.compatibility_id.clone();
        let messenger = Messenger {
            queued_any: std::cell::Cell::new(false),
            node: Node {
                instance: self.settings.instance_id.clone(),
                address: reports[0].address.clone(),
                replica_ranks: replica_ranks(round.ranks)?,
            },
            compatibility: &fingerprint,
        };
        let mut inbox = vec![];
        for (rank, report) in reports.into_iter().enumerate() {
            if rank == 0 {
                inbox = report.inbox;
            }
            for (rid, slot, shard) in report.slots {
                if let Some(import) = self.imports.get_mut(&rid) {
                    if import.slot_index.is_some_and(|i| i != slot) || shard.tp_rank != rank as i64
                    {
                        return Err(protocol(
                            "target ranks disagree on slot or TP shard identity",
                        ));
                    }
                    import.slot_index = Some(slot);
                    if import.allocated.insert(rank) {
                        let bytes = serde_json::to_vec(&shard).map_err(protocol)?.len();
                        if bytes
                            > self
                                .settings
                                .max_pending_bytes
                                .saturating_sub(self.request_bytes)
                        {
                            import.cancelled = true;
                        } else {
                            self.request_bytes += bytes;
                            import.control_bytes += bytes;
                            import.slots.insert(rank, shard);
                        }
                    }
                }
            }
            for (rid, admission, success) in report.fenced {
                if let Some(import) = self
                    .imports
                    .get_mut(&rid)
                    .filter(|i| i.id.reservation_id == admission)
                {
                    if success {
                        import.fenced.insert(rank);
                    } else if !import.cancelled {
                        // No local execution or allocator reuse until the missing
                        // device fence is known to have retired on every rank.
                        import.cancelled = true;
                        let failure = Failure::failed(Phase::Import);
                        import.failure = Some(failure);
                        messenger.cancel(round, &import.source, import.id.clone(), failure);
                        round.fail(&rid, "Decode Ready target landing fence failed", 503);
                    }
                } else if let Some(local) = self.local.get_mut(&rid).filter(|_| {
                    round
                        .outputs
                        .state(&rid)
                        .is_some_and(|s| s.admission == admission)
                }) {
                    if success {
                        local.fenced.insert(rank);
                    } else if !local.cancelled {
                        local.cancelled = true;
                        local.bootstrap_token = None;
                        if let Some(error) = round.outputs.fail_quarantined_ready(&rid) {
                            round.completed.outputs.push(error);
                        }
                    }
                }
            }
            for receipt in report.writes {
                if let Some(local) = self.local.get_mut(&receipt.operation.rid) {
                    if local.claim.as_ref() == Some(&receipt.operation)
                        && receipt.tp_rank == rank as i64
                    {
                        if receipt.retired {
                            local.unretired.remove(&rank);
                            local.receipts.insert(rank, receipt.result.is_ok());
                        } else if !local.receipts.contains_key(&rank) {
                            // A retired receipt is a monotonic fence for this
                            // exact claim; an older replay cannot revoke it.
                            local.unretired.insert(rank);
                            // A failed native WRITE can have unknown retirement.
                            // Keep the source and destination grants quarantined.
                            round.fail(
                                &receipt.operation.rid,
                                "Decode Ready write retirement unconfirmed",
                                503,
                            );
                            let failure = *local
                                .failure
                                .get_or_insert(Failure::failed(Phase::Transfer));
                            if let Some(consumer) = &local.consumer {
                                messenger.cancel(
                                    round,
                                    consumer,
                                    receipt.operation.clone(),
                                    failure,
                                );
                            }
                            round.report_handoff_failure(
                                &receipt.operation,
                                &local.reply_route,
                                &messenger.node.instance,
                                failure,
                                &mut local.failure_reported,
                                local.retirement_nonce.as_deref(),
                            );
                            local.cancelled = true;
                        }
                    }
                }
            }
        }
        if !self.pull_enabled(elapsed) {
            self.query = None;
        }
        if std::mem::take(&mut self.activity) {
            self.last_bootstrap = Some(elapsed);
        }

        if let Some(query) = &mut self.query {
            if matches!(query.window, ReplyWindow::AwaitingClock) {
                query.window =
                    ReplyWindow::WaitingUntil(elapsed.saturating_add(QUERY_REPLY_WAIT_MS));
            }
        }

        let preference_ms = if self.settings.local_peers.len() > 1 {
            self.settings.local_preference_ms
        } else {
            0
        };
        let mut offers: Vec<Offer> = candidates
            .iter()
            .filter_map(|candidate| {
                let local = self.local.get_mut(&candidate.request_id)?;
                local.observe_ready(candidate.ready_sequence, elapsed, preference_ms);
                (local.deadline > now
                    && !local.cancelled
                    && round
                        .outputs
                        .state(&candidate.request_id)
                        .is_some_and(|r| !r.finished()))
                .then(|| Offer {
                    rid: candidate.request_id.clone(),
                    generation: local.generation,
                    admission: candidate.admission_id,
                    ready_generation: candidate.ready_sequence,
                })
            })
            .collect();
        if let Some(metrics) = round.metrics.as_deref_mut() {
            metrics.record_ready_counts(ts_metrics::ReadyCounts {
                unclaimed: supply.unclaimed,
                preparing: supply.preparing_local,
                accepted_waiting: supply.accepted_waiting,
                imports: supply.imports,
                pending_admission: supply.pending_admission,
                awaiting_retirement: self
                    .local
                    .values()
                    .filter(|l| {
                        l.cancelled
                            && l.consumer.is_some()
                            && l.receipts.len() < round.ranks.replica.size()
                    })
                    .count()
                    + self
                        .imports
                        .values()
                        .filter(|i| {
                            i.cancelled && i.stage == ImportStage::ClaimSent && !i.writes_retired
                        })
                        .count(),
            });
        }
        // A remote reservation owns KV and counts against further pulls. It
        // does not reserve a decode permit. Once accepted, it joins the
        // native decode queue and counts in accepted_waiting like local work.
        let local_handshakes = self
            .local
            .values()
            .filter(|local| {
                local.claim.is_some()
                    && local.consumer.is_none()
                    && !local.accepted
                    && !local.cancelled
            })
            .count();
        let local_needed = supply
            .free_execution
            .saturating_sub(local_handshakes)
            .saturating_sub(supply.accepted_waiting);
        for offer in offers.drain(..local_needed.min(offers.len())) {
            let id = claim(
                &offer,
                &messenger.node.instance,
                &messenger.node.instance,
                offer.admission,
            );
            let ok = round
                .scheduler
                .claim_ready(&native(&id, offer.admission), true);
            if !round.votes(ok)? {
                round.fail(
                    &id.rid,
                    "Decode Ready local claim failed rank agreement",
                    503,
                );
                round.finish(&id.rid);
                continue;
            }
            // A local exclusive winner also closes every published remote offer.
            self.preparation_actions.extend(
                self.preparations
                    .close(&offer.rid, offer.admission, CloseReason::Completed, now)
                    .map_err(protocol)?,
            );
            let local = self.local.get_mut(&offer.rid).expect("candidate record");
            local.claim = Some(id.clone());
            // This candidate just left offers. Its new local handshake must
            // count in the very same budget used by a delayed Description.
            supply.preparing_local += 1;
            if let Some(metrics) = &round.metrics {
                metrics.record_ready_claim(ts_metrics::ClaimExecutor::Local);
            }
            round.announce(
                &id,
                "ClaimConfirmed",
                &local.reply_route,
                local.retirement_nonce.as_deref(),
            );
            round.announce(
                &id,
                "ExecutorHello",
                &local.reply_route,
                local.retirement_nonce.as_deref(),
            );
        }
        let imports_before = self.imports.len();
        for raw in inbox {
            let Ok(env) = serde_json::from_slice::<Envelope>(&raw) else {
                if tracing::enabled!(tracing::Level::DEBUG) {
                    tracing::debug!(
                        event = "pd_control_receive_rejected",
                        receiver_instance = messenger.node.instance,
                        payload_sha256 = ControlMessageIdentity::digest_payload(&raw),
                        reason = "malformed_envelope",
                        "Ready control envelope rejected"
                    );
                }
                continue;
            };
            let ignored = if env.version != CONTROL_VERSION {
                Some("version_mismatch")
            } else if env.compatibility != fingerprint {
                Some("compatibility_mismatch")
            } else if env.sender.replica_ranks.is_empty()
                || !env
                    .sender
                    .replica_ranks
                    .windows(2)
                    .all(|pair| pair[0] < pair[1])
            {
                Some("invalid_peer_roster")
            } else if env.sender.instance == messenger.node.instance {
                Some("self_sender")
            } else if !self.settings.peers.contains(&env.sender.address) {
                Some("unconfigured_peer")
            } else if env
                .recipient
                .as_ref()
                .is_some_and(|r| r != &messenger.node.instance)
            {
                Some("recipient_incarnation_mismatch")
            } else {
                None
            };
            if tracing::enabled!(tracing::Level::DEBUG) {
                env.message
                    .diagnostic_identity(&env.sender, env.recipient.as_deref(), &raw)
                    .record_received(
                        &messenger.node.instance,
                        ignored.unwrap_or("passed_envelope_checks"),
                    );
            }
            if ignored.is_some() {
                continue;
            }
            if let Message::Peer(peer_retirement::Control::Present(challenge)) = &env.message {
                let local_idle = self
                    .peer_lifecycle
                    .current(&env.sender.address)
                    .is_some_and(|previous| self.peer_resources_idle(previous));
                let idle = round.votes(local_idle)?;
                if !self.peer_lifecycle.confirm(&env.sender, *challenge, idle) {
                    tracing::debug!(event="pd_peer_discovery_rejected", peer_instance=%env.sender.instance,
                        "Unmatched discovery response cannot replace a native peer");
                }
                continue;
            }
            let remote_intent = matches!(
                &env.message,
                Message::Peer(peer_retirement::Control::Draining)
            );
            let (known, discovery) = self
                .peer_lifecycle
                .observe(&env.sender, remote_intent)
                .map_err(protocol)?;
            if let Some(discovery) = discovery {
                self.send_peer_control(round, &messenger, discovery, elapsed)?;
            }
            if !known {
                // Both endpoints may be discovering a new incarnation at the
                // same time. Replying to its challenge cannot replace a member.
                if let Message::Peer(control @ peer_retirement::Control::Challenge(_)) = env.message
                {
                    let idle = round.votes(self.peer_resources_idle(&env.sender))?;
                    if let Some(response) = self
                        .peer_lifecycle
                        .receive(&env.sender, control, idle)
                        .map_err(protocol)?
                    {
                        self.send_peer_control(round, &messenger, response, elapsed)?;
                    }
                }
                continue;
            }
            if let Message::Peer(control) = env.message {
                let idle = round.votes(self.peer_resources_idle(&env.sender))?;
                let response = self
                    .peer_lifecycle
                    .receive(&env.sender, control, idle)
                    .map_err(protocol)?;
                if !self.peer_lifecycle.available(&env.sender.address)
                    && self
                        .query
                        .as_ref()
                        .is_some_and(|query| query.asked.contains(&env.sender.address))
                {
                    self.query = None;
                }
                if let Some(response) = response {
                    self.send_peer_control(round, &messenger, response, elapsed)?;
                }
                continue;
            }
            let cleanup = matches!(
                &env.message,
                Message::PreparationRevoke(_)
                    | Message::PreparationReleased(_)
                    | Message::PreparationConfirmed(_)
                    | Message::Cancel(_)
                    | Message::Released(_)
            );
            if !self
                .peer_lifecycle
                .ordinary_messages_allowed(&env.sender, cleanup)
            {
                continue;
            }
            self.receive(
                round,
                &messenger,
                &env.sender,
                env.message,
                env.failure,
                raw.len(),
                &offers,
                &supply,
                now,
                elapsed,
            )?;
        }
        // Replies collected for this round precede its no-progress timeout.
        // A busy control thread must not discard a reply already in its inbox.
        if let Some(query) = self.query.as_mut().filter(
            |query| matches!(query.window, ReplyWindow::WaitingUntil(until) if until <= elapsed),
        ) {
            // The timer schedules retry pacing, not a new query identity. Keep
            // the binding until its replacement Probe is actually sent below.
            query.window = ReplyWindow::RetryScheduled;
            self.backoff_ms = self.backoff_ms.saturating_mul(2).min(2000);
            let jitter = self
                .epoch
                .wrapping_mul(37)
                .wrapping_add(u64::from(messenger.node.address.1))
                % 31;
            self.probe_after = elapsed.saturating_add(self.backoff_ms + jitter);
        }
        for ack in std::mem::take(&mut self.acknowledgements) {
            if let Some(import) = self.imports.get_mut(&ack.rid) {
                if import.stage == ImportStage::Imported
                    && wire(&import.id) == ack
                    && import.deadline > now
                    && !import.cancelled
                    && round.outputs.state(&ack.rid).is_some_and(|r| !r.finished())
                {
                    let ok = round
                        .scheduler
                        .accept_ready(&native(&import.id, import.id.reservation_id));
                    let bound = round.outputs.bind_ready(&ack);
                    if !round.votes(ok && bound)? {
                        round.fail(
                            &ack.rid,
                            "Decode Ready target acceptance failed rank agreement",
                            503,
                        );
                        import.cancelled = true;
                        let failure = Failure::failed(Phase::Acceptance);
                        import.failure = Some(failure);
                        messenger.cancel(round, &import.source, import.id.clone(), failure);
                        continue;
                    }
                    import.stage = ImportStage::Accepted;
                    round.migration(
                        &import.id,
                        &import.reply_route,
                        "Migration",
                        Milestone::Accepted,
                        &messenger.node.instance,
                        import.original_retirement_nonce.as_deref(),
                    );
                    self.accepted_replies.insert(
                        ack.rid,
                        AcceptedReply {
                            id: import.id.clone(),
                            source: import.source.clone(),
                            deadline: import.deadline,
                            retry_after: 0,
                            control_bytes: std::mem::take(&mut import.control_bytes),
                        },
                    );
                }
            } else if let Some(local) = self.local.get_mut(&ack.rid) {
                if let Some(id) = local.claim.as_ref().filter(|id| wire(id) == ack) {
                    if local.consumer.is_none()
                        && !local.cancelled
                        && local.deadline > now
                        && round.outputs.state(&ack.rid).is_some_and(|r| !r.finished())
                    {
                        let ok = round.scheduler.accept_ready(&native(id, id.residency_id));
                        let bound = round.outputs.bind_ready(&ack);
                        if !round.votes(ok && bound)? {
                            round.fail(
                                &ack.rid,
                                "Decode Ready local acceptance failed rank agreement",
                                503,
                            );
                            round.finish(&ack.rid);
                            continue;
                        }
                        local.accepted = true;
                    }
                }
            }
        }

        let new_imports = self.imports.len().saturating_sub(imports_before);
        supply.preparing_local = supply.preparing_local.saturating_add(new_imports);
        supply.free_resident = supply.free_resident.saturating_sub(new_imports);
        self.progress(round, &messenger, now, &candidates)?;
        if self
            .query
            .as_ref()
            .is_none_or(|query| matches!(query.window, ReplyWindow::RetryScheduled))
            && elapsed >= self.probe_after
            && self.pull_enabled(elapsed)
            && !self.settings.peers.is_empty()
            && self.deficit(&supply, offers.len()) > 0
            && self
                .settings
                .peers
                .iter()
                .any(|peer| peer != &messenger.node.address && self.peer_lifecycle.available(peer))
        {
            let mut asked = Vec::new();
            for _ in 0..self.settings.peers.len().min(2) {
                let peer = self.settings.peers[self.cursor % self.settings.peers.len()].clone();
                self.cursor = self.cursor.wrapping_add(1);
                if peer != messenger.node.address
                    && !asked.contains(&peer)
                    && self.peer_lifecycle.available(&peer)
                {
                    asked.push(peer);
                }
            }
            // Scanning self or retired peers advances the cursor, but does
            // not supersede a live binding until a Probe is actually queued.
            if !asked.is_empty() {
                self.epoch = self
                    .epoch
                    .checked_add(1)
                    .ok_or_else(|| protocol("query generation exhausted"))?;
                for peer in &asked {
                    messenger.send(round, peer, None, Message::Probe { epoch: self.epoch });
                }
                self.query = Some(Query {
                    epoch: self.epoch,
                    window: ReplyWindow::AwaitingClock,
                    asked,
                    selected: None,
                });
            }
        }
        self.publish_preparations(round, &messenger);
        self.progress_peer_retirement(round, &messenger, pending_control, elapsed)?;
        Ok(())
    }

    fn record_import_grant<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        peer: &Node,
        id: &HandoffId,
    ) {
        let Some(import) = self.imports.get_mut(&id.rid).filter(|import| {
            import.id == *id
                && import.source.instance == peer.instance
                && import.source.address == peer.address
        }) else {
            return;
        };
        if !std::mem::replace(&mut import.granted, true) {
            self.retirement_upgrades
                .push(crate::retirement::Enrollment {
                    rid: id.rid.clone(),
                    admission: id.reservation_id,
                    retirement_nonce: import.original_retirement_nonce.clone(),
                    claim: Some(wire(id)),
                });
            if import.original_retirement_nonce.is_some() {
                round.announce(
                    id,
                    "RetirementEnrolled",
                    &import.reply_route,
                    import.original_retirement_nonce.as_deref(),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn receive<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        net: &Messenger,
        peer: &Node,
        message: Message,
        peer_failure: Option<Failure>,
        payload_bytes: usize,
        offers: &[Offer],
        supply: &ReadySupply,
        now: u64,
        elapsed: u64,
    ) -> Result<(), LoopError> {
        match message {
            Message::Probe { epoch }
                if !self.draining
                    && self.peer_lifecycle.available(&peer.address)
                    && self.accepts_new_transfers()
                    && !self.service_paused
                    && !self.manual_pause =>
            {
                let sibling = self.settings.local_peers.contains(&peer.address);
                if let Some(offer) = offers.iter().find(|o| {
                    self.local
                        .get(&o.rid)
                        .is_some_and(|l| l.can_offer(o, sibling, elapsed))
                }) {
                    net.reply(
                        round,
                        peer,
                        Message::Available {
                            epoch,
                            offer: offer.clone(),
                        },
                    );
                }
            }
            Message::Available { epoch, offer }
                if self.pull_enabled(elapsed) && self.peer_lifecycle.available(&peer.address) =>
            {
                if let Some(query) = &mut self.query {
                    if query.epoch == epoch
                        && query.selected.is_none()
                        && query.asked.contains(&peer.address)
                        && !self.imports.contains_key(&offer.rid)
                        && !self.local.contains_key(&offer.rid)
                        && !self.accepted_replies.contains_key(&offer.rid)
                    {
                        query.selected = Some((peer.clone(), offer.clone()));
                        // The current shared clock predates this send. The next
                        // round starts the Description's no-progress window.
                        query.window = ReplyWindow::AwaitingClock;
                        net.reply(round, peer, Message::Describe { epoch, offer });
                    }
                }
            }
            Message::Describe { epoch, offer }
                if !self.draining
                    && self.peer_lifecycle.available(&peer.address)
                    && self.accepts_new_transfers()
                    && !self.service_paused
                    && !self.manual_pause
                    && offers.contains(&offer) =>
            {
                let Some(local) = self.local.get(&offer.rid).filter(|l| {
                    l.can_offer(
                        &offer,
                        self.settings.local_peers.contains(&peer.address),
                        elapsed,
                    )
                }) else {
                    return Ok(());
                };
                let Some(state) = round.outputs.state(&offer.rid) else {
                    return Ok(());
                };
                let [token] = state.output_ids.as_slice() else {
                    return Ok(());
                };
                let resume = ReadyResume {
                    request: local.input.clone(),
                    prompt_ids: state.prompt_ids.clone(),
                    bootstrap_token: *token,
                    max_new_tokens: u32::try_from(state.max_new_tokens).map_err(protocol)?,
                    cached_tokens: u32::try_from(state.cached_tokens).map_err(protocol)?,
                    prefix_end_seq: 1,
                    next_output_seq: 2,
                    deadline_unix_ms: local.deadline,
                    reply_route: local.reply_route.clone().into_bytes(),
                    fingerprint: net.compatibility.into(),
                };
                if let Some(source) = round.shards(&offer.rid)? {
                    let lease = PreparationLeaseId {
                        rid: offer.rid.clone(),
                        request_generation: offer.generation,
                        landing_id: net.node.instance.clone(),
                        residency_id: offer.admission,
                        ready_generation: offer.ready_generation,
                        target_id: peer.instance.clone(),
                        query_epoch: epoch,
                        deadline_unix_ms: local.deadline,
                    };
                    if self.preparations.source_epoch_closed(peer, epoch) {
                        return Ok(());
                    }
                    if self.record_count() >= self.settings.max_pending_requests
                        && !self.preparations.has_source(&lease, peer)
                    {
                        return Ok(());
                    }
                    self.preparations
                        .register(lease.clone(), peer.clone(), peer.replica_ranks.clone())
                        .map_err(protocol)?;
                    net.reply(
                        round,
                        peer,
                        Message::Description {
                            lease,
                            epoch,
                            offer,
                            resume,
                            source,
                        },
                    );
                }
            }
            Message::Description {
                lease,
                epoch,
                offer,
                resume,
                source,
            } => {
                if lease.rid != offer.rid
                    || lease.request_generation != offer.generation
                    || lease.residency_id != offer.admission
                    || lease.ready_generation != offer.ready_generation
                    || lease.query_epoch != epoch
                    || lease.deadline_unix_ms != resume.deadline_unix_ms
                {
                    return Err(protocol(
                        "Description lease does not match its continuation",
                    ));
                }
                let matches = !round
                    .admission_sessions
                    .is_closed(&offer.rid, offer.generation)
                    && self.pull_enabled(elapsed)
                    && self.query.as_ref().is_some_and(|query| {
                        query.epoch == epoch
                            && query.selected.as_ref().is_some_and(|(p, o)| {
                                p.address == peer.address
                                    && p.instance == peer.instance
                                    && o == &offer
                            })
                    });
                match self
                    .preparations
                    .description(peer, lease.clone(), matches)
                    .map_err(protocol)?
                {
                    DescriptionDecision::Existing { .. } => return Ok(()),
                    DescriptionDecision::ClosedNeedsQuiescent => {
                        self.reject_preparation(round, peer, lease, true, now)?;
                        return Ok(());
                    }
                    DescriptionDecision::New => {}
                }
                self.query = None;
                self.probe_after = elapsed.saturating_add(self.backoff_ms);
                if self.deficit(supply, offers.len()) == 0
                    || resume.validate(now, net.compatibility).is_err()
                    || payload_bytes
                        > self
                            .settings
                            .max_pending_bytes
                            .saturating_sub(self.request_bytes)
                    || self.record_count() >= self.settings.max_pending_requests
                    || source.len() != round.ranks.replica.size()
                    || source
                        .iter()
                        .enumerate()
                        .any(|(i, s)| s.tp_rank != i as i64 || s.tp_size != source.len() as i64)
                    || self.accepted_replies.contains_key(&offer.rid)
                    || round.outputs.state(&offer.rid).is_some()
                    || round.scheduler.request_token_size(&offer.rid) >= 0
                {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                }
                let Ok((false, mut messages)) = relay::decode(&resume.request) else {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                };
                if messages.len() != 1 {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                }
                let Some(EngineRequest::Add(original)) = messages.pop() else {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                };
                let Ok((rid, generation, deadline, route)) = metadata(&original) else {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                };
                if rid != offer.rid
                    || generation != offer.generation
                    || deadline != resume.deadline_unix_ms
                    || route.as_bytes() != resume.reply_route
                    || original.input_ids.as_ref() != Some(&resume.prompt_ids)
                    || !((0..round.limits.vocab_size).contains(&i64::from(resume.bootstrap_token)))
                    || resume.prefix_end_seq != 1
                    || resume.next_output_seq != 2
                {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                }
                let reply_route = route.to_owned();
                if round.admission_sessions.observe_request(&original).is_err() {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                }
                let session_input = original.clone();
                let Some(Admitted::Run(mut admission)) = ingress::admit(*original, round.limits)
                else {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                };
                if admission.state.max_new_tokens != i64::from(resume.max_new_tokens) {
                    self.reject_preparation(round, peer, lease.clone(), false, now)?;
                    return Ok(());
                }
                round.outputs.assign_admission(&mut admission.state);
                let reservation = admission.state.admission;
                let id = claim(&offer, &peer.instance, &net.node.instance, reservation);
                let original_retirement_nonce = admission.state.retirement_nonce.take();
                round
                    .admission_sessions
                    .mark_request_admitted(&session_input, reservation)
                    .map_err(protocol)?;
                self.preparations
                    .assign_admission(&lease, reservation)
                    .map_err(protocol)?;
                self.retirement_enrollments
                    .push(crate::retirement::Enrollment {
                        rid: offer.rid.clone(),
                        admission: reservation,
                        retirement_nonce: None,
                        claim: Some(wire(&id)),
                    });
                admission.spec.admission_id = reservation;
                admission.spec.imported_ready = true;
                admission.spec.max_cached_prefix_tokens = 0;
                // P has already finished. The Ready transport, after ordinary
                // grammar admission, supplies this request's D-to-D bootstrap.
                admission.bootstrap = None;
                let capacity = round.scheduler.try_reserve_admission(&admission.spec);
                if !round.votes(capacity.as_ref().is_ok_and(|value| value.is_some()))? {
                    // No Claim was made. Drop any locally acquired resources;
                    // the source remains available for local or other execution.
                    return Ok(());
                }
                let capacity = capacity
                    .expect("replica reservation succeeded")
                    .expect("present");
                // Every later reply this round sees this bounded preparation.
                // Physical resources are already reserved while grammar is
                // prepared. Before Claim, failure leaves the source Ready.
                self.request_bytes += payload_bytes;
                self.imports.insert(
                    offer.rid.clone(),
                    Import {
                        id: id.clone(),
                        lease,
                        original_retirement_nonce,
                        granted: false,
                        source: peer.clone(),
                        stage: ImportStage::Preparing,
                        resume,
                        reply_route,
                        deadline,
                        slots: BTreeMap::new(),
                        allocated: BTreeSet::new(),
                        control_bytes: payload_bytes,
                        slot_index: None,
                        source_shards: source,
                        fenced: BTreeSet::new(),
                        retry_after: 0,
                        transfer_bytes: 0,
                        cancelled: false,
                        failure: None,
                        writes_retired: false,
                    },
                );
                round.admissions.push((*admission, capacity));
                self.backoff_ms = 10;
            }
            Message::Claim {
                lease,
                id,
                destination,
            } => {
                if lease.rid != id.rid
                    || lease.request_generation != id.request_generation
                    || lease.landing_id != id.landing_id
                    || lease.residency_id != id.residency_id
                    || lease.ready_generation != id.ready_generation
                    || lease.target_id != id.executor_id
                {
                    return Err(protocol("Claim does not match its preparation lease"));
                }
                if id.executor_id != peer.instance || id.landing_id != net.node.instance {
                    return Ok(());
                }
                let rid = &id.rid;
                let Some(local) = self.local.get(rid) else {
                    net.reply(round, peer, Message::Copied { id, success: false });
                    return Ok(());
                };
                if local.declined.contains(&id.claim_id)
                    || local.offers_closed && local.claim.as_ref() != Some(&id)
                {
                    net.reply(round, peer, Message::Copied { id, success: false });
                    return Ok(());
                }
                if local.claim.as_ref() == Some(&id) {
                    net.reply(round, peer, Message::ClaimGranted(id.clone()));
                    if local.receipts.len() == round.ranks.replica.size() {
                        let success = local.receipts.values().all(|ok| *ok) && !local.cancelled;
                        net.reply(round, peer, Message::Copied { id, success });
                    }
                    return Ok(());
                }
                // A revoked *new* claim cannot start a WRITE. An already granted
                // exact claim above must keep waiting for its real rank receipts.
                if !self.preparations.contains_source(&lease, peer) {
                    net.reply(round, peer, Message::Copied { id, success: false });
                    return Ok(());
                }
                let offered = offers.iter().any(|o| {
                    o.rid == *rid
                        && o.admission == id.residency_id
                        && o.generation == id.request_generation
                        && o.ready_generation == id.ready_generation
                });
                if !self.accepts_new_transfers()
                    || self.service_paused
                    || self.manual_pause
                    || !offered
                    || local.claim.is_some()
                    || local.cancelled
                    || local.deadline <= now
                    || destination.len() != round.ranks.replica.size()
                    || id.claim_id != format!("{}/{}", peer.instance, id.reservation_id)
                {
                    self.decline(round, net, peer, id);
                    return Ok(());
                }
                let Some(source) = round.shards(rid)? else {
                    self.decline(round, net, peer, id);
                    return Ok(());
                };
                let bytes = transfer_bytes(round.transport, &id, &source, &destination);
                let used = self.local.values().map(|l| l.bytes).sum::<u64>();
                let Some(bytes) =
                    bytes.filter(|b| *b <= self.settings.max_transfer_bytes.saturating_sub(used))
                else {
                    self.decline(round, net, peer, id);
                    return Ok(());
                };
                // Reserve the scarce native task on every shard before the claim
                // becomes exclusive. Failed agreement drops all successful guards.
                let permit = round.transport.reserve_write(&id);
                if !round.votes(permit.is_ok())? {
                    // Do not promise non-submission for a reusable claim id: a
                    // delayed retry could otherwise write into a freed target.
                    // The target retains its bounded grant and retries normally;
                    // this source stays unclaimed for local or other consumers.
                    drop(permit);
                    return Ok(());
                }
                let permit = permit.expect("all ranks reserved a native writer");
                let granted = round
                    .scheduler
                    .claim_ready(&native(&id, id.residency_id), false);
                if !round.votes(granted)? {
                    if !round.votes(!granted)? {
                        // No shard began writing. Undo the selected native claims
                        // and terminate this attempt on the entire source replica.
                        if granted {
                            round.scheduler.retire_ready(&native(&id, id.residency_id));
                        }
                        round.fail(rid, "Decode Ready source claim failed rank agreement", 503);
                        round.finish(rid);
                    }
                    self.decline(round, net, peer, id);
                    return Ok(());
                }
                self.preparations
                    .mark_winner(&lease, peer, id.reservation_id)
                    .map_err(protocol)?;
                self.preparation_actions.extend(
                    self.preparations
                        .close(&id.rid, id.residency_id, CloseReason::Completed, now)
                        .map_err(protocol)?,
                );
                net.reply(round, peer, Message::ClaimGranted(id.clone()));
                let local = self.local.get_mut(rid).expect("source present");
                local.claim = Some(id.clone());
                local.consumer = Some(peer.clone());
                local.bytes = bytes;
                if let Some(metrics) = &round.metrics {
                    metrics.record_ready_claim(ts_metrics::ClaimExecutor::Remote);
                }
                round.migration(
                    &id,
                    &local.reply_route,
                    "ClaimConfirmed",
                    Milestone::ClaimConfirmed,
                    &net.node.instance,
                    local.retirement_nonce.as_deref(),
                );
                let me = round.ranks.replica.index();
                if let Err(error) = round.transport.start_reserved_write(
                    permit,
                    id.clone(),
                    source[me].clone(),
                    destination[me].clone(),
                    self.settings.max_transfer_bytes,
                ) {
                    self.failures.push(WriteReceipt {
                        operation: id,
                        tp_rank: me as i64,
                        bytes: 0,
                        retired: true,
                        result: Err(error),
                    });
                }
            }
            Message::ClaimGranted(id) => {
                self.record_import_grant(round, peer, &id);
            }
            Message::PreparationRevoke(lease) => {
                let quiescent = self.preparations.closed_query_epoch(peer) >= lease.query_epoch;
                self.reject_preparation(round, peer, lease, quiescent, now)?;
            }
            Message::PreparationReleased(proof) => {
                self.preparation_actions.push(
                    self.preparations
                        .receive_released(peer, proof)
                        .map_err(protocol)?,
                );
            }
            Message::PreparationConfirmed(lease) => {
                self.preparations.confirm(peer, &lease).map_err(protocol)?;
            }
            Message::Copied { id, success } => {
                // Success is also positive exclusive-grant evidence if the
                // earlier idempotent notification was lost at the PD socket.
                if success {
                    self.record_import_grant(round, peer, &id);
                }
                let Some(import) = self.imports.get_mut(&id.rid).filter(|i| {
                    i.id == id
                        && i.source.instance == peer.instance
                        && i.source.address == peer.address
                        && i.stage == ImportStage::ClaimSent
                }) else {
                    return Ok(());
                };
                import.writes_retired = true;
                self.request_bytes -= import.control_bytes;
                import.control_bytes = 0;
                import.source_shards = Vec::new();
                import.slots.clear();
                import.resume.request = Vec::new();
                import.resume.prompt_ids = Vec::new();
                if !success || import.cancelled || now >= import.deadline {
                    if success {
                        let failure = *import.failure.get_or_insert_with(|| {
                            if now >= import.deadline {
                                Failure::deadline(Phase::Transfer)
                            } else {
                                Failure::cancelled(Phase::Transfer)
                            }
                        });
                        net.cancel(round, peer, id, failure);
                    }
                    import.cancelled = true;
                    // A denied reservation has no client-visible execution owner.
                    return Ok(());
                }
                // Retain enough of this reservation's control budget for a receipt
                // that can outlive the final output until the source has retired.
                let reply_bytes = serde_json::to_vec(&(&id, &import.source))
                    .map_err(protocol)?
                    .len();
                if reply_bytes
                    > self
                        .settings
                        .max_pending_bytes
                        .saturating_sub(self.request_bytes)
                {
                    import.cancelled = true;
                    let failure = Failure::failed(Phase::Import);
                    import.failure = Some(failure);
                    net.cancel(round, peer, id, failure);
                    return Ok(());
                }
                self.request_bytes += reply_bytes;
                import.control_bytes = reply_bytes;
                let token = import.resume.bootstrap_token;
                let complete = round
                    .scheduler
                    .complete_ready_import(&id.rid, id.reservation_id, token)
                    .map_err(|e| protocol(e.what()))?;
                let claimed = complete
                    && round
                        .scheduler
                        .claim_ready(&native(&id, id.reservation_id), true);
                if !round.votes(claimed)? {
                    import.cancelled = true;
                    let failure = Failure::failed(Phase::Import);
                    import.failure = Some(failure);
                    net.cancel(round, peer, id, failure);
                    return Ok(());
                }
                round.outputs.remote_prefill_done(
                    &id.rid,
                    token,
                    i64::from(import.resume.cached_tokens),
                    None,
                    None,
                    (SystemTime::now(), Instant::now()),
                );
                round.outputs.acknowledge_prefill_output(&id.rid);
                let fence = round.device.land_ready(import.slot_index);
                self.fences
                    .insert((id.rid.clone(), id.reservation_id), fence);
                import.stage = ImportStage::Fencing;
            }
            Message::Accepted(id) => {
                if let Some(local) = self.local.get_mut(&id.rid).filter(|l| {
                    l.claim.as_ref() == Some(&id)
                        && l.consumer.as_ref().is_some_and(|p| {
                            p.instance == peer.instance && p.address == peer.address
                        })
                }) {
                    local.accepted = true;
                } else if id.landing_id == net.node.instance
                    && id.executor_id == peer.instance
                    && round
                        .outputs
                        .state(&id.rid)
                        .is_none_or(|state| state.admission != id.residency_id)
                {
                    // The source already released this exact residency. A lost
                    // confirmation must not force it to retain a tombstone.
                    net.reply(round, peer, Message::Released(id));
                }
            }
            Message::Released(id) => {
                if self.accepted_replies.get(&id.rid).is_some_and(|reply| {
                    reply.id == id
                        && reply.source.instance == peer.instance
                        && reply.source.address == peer.address
                }) {
                    let reply = self
                        .accepted_replies
                        .remove(&id.rid)
                        .expect("matching receipt");
                    self.request_bytes -= reply.control_bytes;
                }
            }
            Message::Cancel(id) => {
                if let Some(import) = self.imports.get_mut(&id.rid).filter(|i| {
                    i.id == id
                        && i.source.instance == peer.instance
                        && i.source.address == peer.address
                }) {
                    import.cancelled = true;
                    import.failure.get_or_insert(
                        peer_failure.unwrap_or_else(|| Failure::cancelled(import.stage.phase())),
                    );
                    round.outputs.mark_abort(&id.rid, false);
                } else if let Some(local) = self.local.get_mut(&id.rid).filter(|l| {
                    l.claim.as_ref() == Some(&id)
                        && l.consumer.as_ref().is_some_and(|p| {
                            p.instance == peer.instance && p.address == peer.address
                        })
                }) {
                    local.cancelled = true;
                    local.failure.get_or_insert(
                        peer_failure.unwrap_or_else(|| Failure::cancelled(Phase::Handoff)),
                    );
                    round.fail(
                        &id.rid,
                        "Decode Ready consumer cancelled before handoff",
                        503,
                    );
                } else if id.executor_id == peer.instance && id.landing_id == net.node.instance {
                    // A withdrawal can race the original Claim. Record denial before
                    // confirming non-submission so no delayed copy can use freed pages.
                    self.decline(round, net, peer, id);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn decline<D: DataPlane, F: Frontend>(
        &mut self,
        round: &Round<D, F>,
        net: &Messenger,
        peer: &Node,
        id: HandoffId,
    ) {
        if let Some(local) = self
            .local
            .get_mut(&id.rid)
            .filter(|l| l.generation == id.request_generation)
        {
            if local.declined.len() < 32 {
                local.declined.insert(id.claim_id.clone());
            } else {
                local.offers_closed = true;
            }
        }
        net.reply(round, peer, Message::Copied { id, success: false });
    }

    pub(crate) fn land_source(
        &mut self,
        rid: &str,
        admission: u64,
        token: i32,
        fence: Result<mpsc::Receiver<Result<(), String>>, DataPlaneError>,
    ) {
        let local = self
            .local
            .get_mut(rid)
            .expect("registered local Ready admission");
        local.admission = Some(admission);
        local.bootstrap_token = Some(token);
        self.fences.insert((rid.to_owned(), admission), fence);
    }
    fn progress<D: DataPlane, F: Frontend>(
        &mut self,
        round: &mut Round<D, F>,
        net: &Messenger,
        now: u64,
        candidates: &[ts_scheduler::ReadyCandidate],
    ) -> Result<(), LoopError> {
        self.accepted_replies.retain(|rid, reply| {
            if now >= reply.deadline && !self.imports.contains_key(rid) {
                self.request_bytes -= reply.control_bytes;
                return false;
            }
            if now >= reply.retry_after {
                net.reply(round, &reply.source, Message::Accepted(reply.id.clone()));
                reply.retry_after = now.saturating_add(250);
            }
            true
        });
        let mut outgoing = Vec::new();
        let unclaimed: BTreeSet<_> = candidates.iter().map(|o| o.request_id.as_str()).collect();
        for (rid, local) in &mut self.local {
            if local.fenced.len() == round.ranks.replica.size() {
                if let Some(token) = local.bootstrap_token.take() {
                    round.completed.events.push(event(
                        ForwardEventKind::PdRemotePrefillDone,
                        rid,
                        token,
                    ));
                }
            }
            if now >= local.deadline && !(local.accepted && local.consumer.is_some()) {
                round.fail(rid, "Decode Ready request deadline exceeded", 504);
                if local.claim.is_none() && !local.cancelled {
                    local.cancelled = true;
                    self.cancel_pd.push(rid.clone());
                }
            }
            let aborted = round.outputs.state(rid).is_some_and(|r| r.to_abort);
            if let (Some(id), Some(consumer)) = (&local.claim, &local.consumer) {
                if aborted && !local.cancelled {
                    local.cancelled = true;
                    let phase = if local.receipts.len() < round.ranks.replica.size() {
                        Phase::Transfer
                    } else {
                        Phase::Handoff
                    };
                    let failure = *local.failure.get_or_insert_with(|| {
                        if now >= local.deadline {
                            Failure::deadline(phase)
                        } else {
                            Failure::cancelled(phase)
                        }
                    });
                    net.cancel(round, consumer, id.clone(), failure);
                }
                if now >= local.deadline && !local.accepted {
                    let phase = if local.receipts.len() < round.ranks.replica.size() {
                        Phase::Transfer
                    } else {
                        Phase::Handoff
                    };
                    let failure = *local.failure.get_or_insert(Failure::deadline(phase));
                    round.report_handoff_failure(
                        id,
                        &local.reply_route,
                        &net.node.instance,
                        failure,
                        &mut local.failure_reported,
                        local.retirement_nonce.as_deref(),
                    );
                }
                if local.receipts.len() != round.ranks.replica.size() {
                    continue;
                }
                let ok = local.receipts.values().all(|ok| *ok);
                if local.bytes != 0 {
                    net.reply(
                        round,
                        consumer,
                        Message::Copied {
                            id: id.clone(),
                            success: ok && !local.cancelled,
                        },
                    );
                    local.bytes = 0;
                }
                if !ok {
                    round.fail(rid, "Decode Ready native write failed", 503);
                    local
                        .failure
                        .get_or_insert(Failure::failed(Phase::Transfer));
                    local.cancelled = true;
                }
                if local.accepted || local.cancelled {
                    let retired = round.scheduler.retire_ready(&native(id, id.residency_id));
                    if !round.votes(retired)? {
                        return Err(protocol("source retirement diverged across ranks"));
                    }
                    if local.cancelled {
                        if local.accepted {
                            // The executor already owns the definitive output outcome.
                            if !std::mem::replace(&mut local.failure_reported, true) {
                                round.announce(
                                    id,
                                    "Failed",
                                    &local.reply_route,
                                    local.retirement_nonce.as_deref(),
                                );
                            }
                        } else {
                            let failure = local
                                .failure
                                .unwrap_or_else(|| Failure::cancelled(Phase::Handoff));
                            round.report_handoff_failure(
                                id,
                                &local.reply_route,
                                &net.node.instance,
                                failure,
                                &mut local.failure_reported,
                                local.retirement_nonce.as_deref(),
                            );
                        }
                        round.migration(
                            id,
                            &local.reply_route,
                            "Migration",
                            Milestone::Released,
                            &net.node.instance,
                            local.retirement_nonce.as_deref(),
                        );
                    } else {
                        round.migration(
                            id,
                            &local.reply_route,
                            "LandingReleased",
                            Milestone::Released,
                            &net.node.instance,
                            local.retirement_nonce.as_deref(),
                        );
                        net.reply(round, consumer, Message::Released(id.clone()));
                    }
                    round.outputs.release_landing(rid);
                    outgoing.push(rid.clone());
                }
            } else if aborted
                && ((local.claim.is_some() && !local.accepted)
                    || (local.claim.is_none() && unclaimed.contains(rid.as_str())))
            {
                round.finish(rid);
            }
        }
        round.completed.released.extend(outgoing);

        let accepts_new_transfers = self.accepts_new_transfers();
        let mut bytes = self.imports.values().map(|i| i.transfer_bytes).sum::<u64>();
        for (rid, import) in &mut self.imports {
            let expired = now >= import.deadline;
            if expired {
                round.fail(rid, "Decode Ready import deadline exceeded", 504);
            }
            if round.outputs.state(rid).is_some_and(|r| r.to_abort) || expired {
                let phase = import.stage.phase();
                let failure = *import.failure.get_or_insert_with(|| {
                    if expired {
                        Failure::deadline(phase)
                    } else {
                        Failure::cancelled(phase)
                    }
                });
                if !import.cancelled
                    && !matches!(
                        import.stage,
                        ImportStage::Preparing | ImportStage::Reserving
                    )
                {
                    net.cancel(round, &import.source, import.id.clone(), failure);
                }
                import.cancelled = true;
            }
            if import.stage == ImportStage::Fencing
                && import.fenced.len() == round.ranks.replica.size()
            {
                // A cancellation can cross the last completed device fence. The
                // import remains an observed fact even without an executor hello.
                let kind = if import.cancelled {
                    "Migration"
                } else {
                    "ExecutorHello"
                };
                round.migration(
                    &import.id,
                    &import.reply_route,
                    kind,
                    Milestone::Imported,
                    &net.node.instance,
                    import.original_retirement_nonce.as_deref(),
                );
                import.stage = ImportStage::Imported;
            }
            if import.stage == ImportStage::ClaimSent
                && now >= import.retry_after
                && !import.writes_retired
            {
                if import.cancelled {
                    let failure = import
                        .failure
                        .unwrap_or_else(|| Failure::cancelled(Phase::Transfer));
                    net.cancel(round, &import.source, import.id.clone(), failure);
                } else {
                    net.reply(
                        round,
                        &import.source,
                        Message::Claim {
                            lease: import.lease.clone(),
                            id: import.id.clone(),
                            destination: import.slots.values().cloned().collect(),
                        },
                    );
                }
                import.retry_after = now.saturating_add(500);
            }
            if import.cancelled {
                if matches!(import.stage, ImportStage::Accepted | ImportStage::Fencing) {
                    // A running request follows ordinary commit and abort retirement.
                    continue;
                }
                // The native allocation plan can still be in the forward FIFO:
                // wait for every member's slot fence before allowing reuse.
                if import.slot_index.is_some()
                    && import.allocated.len() != round.ranks.replica.size()
                {
                    continue;
                }
                if !matches!(
                    import.stage,
                    ImportStage::Preparing | ImportStage::Reserving
                ) && !import.writes_retired
                {
                    continue;
                }
                if import.stage == ImportStage::Reserving
                    && import.allocated.is_empty()
                    && !round.scheduler.can_abort_before_admission(rid)
                {
                    continue;
                }
                round.outputs.release_landing(rid);
                if round.scheduler.request_token_size(rid) >= 0 {
                    round
                        .completed
                        .events
                        .push(event(ForwardEventKind::Abort, rid, -1));
                }
                round.completed.released.push(rid.clone());
                continue;
            }
            if !accepts_new_transfers
                && matches!(
                    import.stage,
                    ImportStage::Preparing | ImportStage::Reserving
                )
            {
                continue;
            }
            if import.stage == ImportStage::Preparing {
                // Submission happens only after the shared grammar queue has
                // installed a matcher on every replica rank. No Claim or KV
                // landing allocation is allowed while it is still compiling.
                let submitted = round.scheduler.request_token_size(rid) >= 0;
                if !round.votes(submitted)? {
                    continue;
                }
                let enrolled = round.transport.begin_import(&import.id).is_ok();
                if !round.votes(enrolled)? {
                    round.outputs.release_landing(rid);
                    round
                        .completed
                        .events
                        .push(event(ForwardEventKind::Abort, rid, -1));
                    round.completed.released.push(rid.clone());
                    continue;
                }
                import.stage = ImportStage::Reserving;
                round
                    .completed
                    .events
                    .push(event(ForwardEventKind::PdBootstrapped, rid, -1));
            }
            if import.stage == ImportStage::Reserving
                && import.slots.len() == round.ranks.replica.size()
            {
                let destination: Vec<_> = import.slots.values().cloned().collect();
                if let Some(required) = transfer_bytes(
                    round.transport,
                    &import.id,
                    &import.source_shards,
                    &destination,
                )
                .filter(|b| *b <= self.settings.max_transfer_bytes.saturating_sub(bytes))
                {
                    bytes += required;
                    import.transfer_bytes = required;
                    import.stage = ImportStage::ClaimSent;
                    import.retry_after = now.saturating_add(500);
                    net.reply(
                        round,
                        &import.source,
                        Message::Claim {
                            lease: import.lease.clone(),
                            id: import.id.clone(),
                            destination,
                        },
                    );
                } else {
                    import.cancelled = true;
                }
            }
        }
        Ok(())
    }
}

fn transfer_bytes(
    transport: &dyn ReadyTransport,
    id: &HandoffId,
    source: &[ReadyShard],
    destination: &[ReadyShard],
) -> Option<u64> {
    if source.is_empty() || source.len() != destination.len() {
        return None;
    }
    source
        .iter()
        .zip(destination)
        .enumerate()
        .try_fold(0u64, |total, (index, (from, to))| {
            if from.tp_rank != index as i64
                || to.tp_rank != index as i64
                || from.tp_size != source.len() as i64
            {
                return None;
            }
            total.checked_add(transport.validate_shards(from, to, id).ok()?)
        })
}
