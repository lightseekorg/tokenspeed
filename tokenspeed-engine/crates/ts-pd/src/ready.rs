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

//! The first-decode handoff between two already running Decode replicas.
//! The coordinator owns the claim, the native scheduler owns the pages. A
//! manifest is published only after the forward thread sanitized those pages.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
};

use bytes::Bytes;
use ring::hmac;
use serde::{Deserialize, Serialize};

use super::{DecodePeer, Shared};
use crate::{
    layout::{
        contract::{validate_peer, Contract},
        copies::{Source, Transfer},
        manifest::{build_manifest, logical_slot_count, validate_manifest, Manifest},
    },
    BatchRows, Copy,
};

/// Same-version protocol. New required state needs a new version.
pub const VERSION: u16 = 1;
const CONTROL_TAG: &[u8] = b"DecodeReady/1";
const MAX_CONTROL_BYTES: usize = 8 << 20;
const MAX_INBOX_BYTES: usize = 32 << 20;
const MAX_RECORDS: usize = 4096;

/// Completion of one local control-socket write, never a remote resource ACK.
#[derive(Clone)]
pub struct ControlSendTicket(Arc<Mutex<Option<Result<(), String>>>>);

pub(crate) struct ControlSendCompletion(Arc<Mutex<Option<Result<(), String>>>>);

impl ControlSendTicket {
    pub(crate) fn pending() -> (Self, ControlSendCompletion) {
        let result = Arc::new(Mutex::new(None));
        (Self(result.clone()), ControlSendCompletion(result))
    }

    /// A synchronous transport has already completed its local write.
    pub fn local_completed() -> Self {
        Self(Arc::new(Mutex::new(Some(Ok(())))))
    }

    /// Observe the actual write result without waiting on the serving thread.
    pub fn try_result(&self) -> Option<Result<(), String>> {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }
}

impl ControlSendCompletion {
    pub(crate) fn complete(&mut self, result: Result<(), String>) {
        let mut outcome = self.0.lock().unwrap_or_else(|error| error.into_inner());
        if outcome.is_none() {
            *outcome = Some(result);
        }
    }
}

impl Drop for ControlSendCompletion {
    fn drop(&mut self) {
        self.complete(Err("PD control write was abandoned".into()));
    }
}

/// Bounded native task slots, reserved before a source confirms a claim.
#[derive(Debug)]
pub struct WriteCapacity {
    slots: Mutex<Vec<bool>>,
}

impl WriteCapacity {
    /// Create an explicitly bounded pool (validated startup range: 1..=4096).
    pub fn new(limit: usize) -> Arc<Self> {
        assert!((1..=MAX_RECORDS).contains(&limit));
        Arc::new(Self {
            slots: Mutex::new(vec![false; limit]),
        })
    }

    /// Return configured slots and occupied reservations.
    pub fn status(&self) -> (usize, usize) {
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        (slots.len(), slots.iter().filter(|used| **used).count())
    }

    /// Reserve a slot for this exact handoff until the returned guard drops.
    pub fn reserve(self: &Arc<Self>, operation: &HandoffId) -> Result<WritePermit, String> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let index = slots
            .iter()
            .position(|used| !used)
            .ok_or("Decode Ready writer limit")?;
        slots[index] = true;
        Ok(WritePermit {
            capacity: self.clone(),
            index,
            operation: operation.clone(),
        })
    }
}

/// Owns the nonce scratch slot until submission fails or native access retires.
/// Dropping an unsubmitted reservation leaves the source candidate claimable.
#[derive(Debug)]
pub struct WritePermit {
    capacity: Arc<WriteCapacity>,
    index: usize,
    operation: HandoffId,
}

impl Drop for WritePermit {
    fn drop(&mut self) {
        self.capacity
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())[self.index] = false;
    }
}

/// A pool-scoped key shared with the directly configured D replicas.
#[derive(Clone)]
pub struct ControlKey {
    control: hmac::Key,
    descriptor: hmac::Key,
}

impl std::fmt::Debug for ControlKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ControlKey")
    }
}

impl ControlKey {
    /// Pool startup requires exactly 32 bytes of key material.
    pub fn new(raw: &[u8]) -> Result<Self, String> {
        if raw.len() != 32 {
            return Err("Decode Ready requires a 32-byte pool key".into());
        }
        let master = hmac::Key::new(hmac::HMAC_SHA256, raw);
        let derive =
            |label: &[u8]| hmac::Key::new(hmac::HMAC_SHA256, hmac::sign(&master, label).as_ref());
        Ok(Self {
            control: derive(b"DecodeReady/control/v1"),
            descriptor: derive(b"DecodeReady/native-shard/v1"),
        })
    }

    fn seal_control(&self, payload: Vec<u8>) -> Vec<Bytes> {
        vec![
            Bytes::from_static(CONTROL_TAG),
            Bytes::copy_from_slice(hmac::sign(&self.control, &payload).as_ref()),
            Bytes::from(payload),
        ]
    }

    pub(super) fn open_control(&self, frames: &[Bytes]) -> Option<Bytes> {
        let [tag, mac, payload] = frames else {
            return None;
        };
        if tag.as_ref() != CONTROL_TAG || payload.is_empty() || payload.len() > MAX_CONTROL_BYTES {
            return None;
        }
        hmac::verify(&self.control, payload, mac).ok()?;
        Some(payload.clone())
    }
}

// A native session address can be reused after process restart. Before the
// first payload WRITE, read the current reservation's nonce through the same
// cached native segment handle. The coordinator retains the target pages and
// nonce until every submitted operation on that handle retires.
const NONCE_BYTES: usize = 32;

struct Nonces {
    words: Box<[[u8; NONCE_BYTES]]>,
    free: Vec<usize>,
}

pub(crate) struct NoncePool {
    published: Mutex<Nonces>,
    // An unretired native READ reserves its own word until safely fenced.
    scratch: Box<[Mutex<[u8; NONCE_BYTES]>]>,
    writers: Arc<WriteCapacity>,
}

impl NoncePool {
    pub(crate) fn new(write_tasks: usize) -> Self {
        Self {
            published: Mutex::new(Nonces {
                words: vec![[0; NONCE_BYTES]; MAX_RECORDS].into_boxed_slice(),
                free: (0..MAX_RECORDS).rev().collect(),
            }),
            writers: WriteCapacity::new(write_tasks),
            scratch: (0..write_tasks)
                .map(|_| Mutex::new([0; NONCE_BYTES]))
                .collect(),
        }
    }

    pub(crate) fn regions(&self) -> [(usize, usize); 2] {
        let slots = self.published.lock().expect("nonce pool lock");
        [
            (
                slots.words.as_ptr() as usize,
                slots.words.len() * NONCE_BYTES,
            ),
            (
                self.scratch.as_ptr() as usize,
                std::mem::size_of_val(self.scratch.as_ref()),
            ),
        ]
    }

    fn reserve(self: &Arc<Self>, nonce: &str) -> Result<NonceLease, String> {
        let bytes: &[u8; NONCE_BYTES] = nonce
            .as_bytes()
            .try_into()
            .map_err(|_| "bad native nonce length")?;
        let mut slots = self.published.lock().expect("nonce pool lock");
        let index = slots
            .free
            .pop()
            .ok_or("Decode Ready native nonce pool is full")?;
        slots.words[index] = *bytes;
        Ok(NonceLease {
            pool: self.clone(),
            index,
            address: slots.words[index].as_ptr() as u64,
        })
    }

    fn verify(
        &self,
        engine: &ts_mooncake::Engine,
        target: &ReadyShard,
        index: usize,
    ) -> Result<(), NativeFailure> {
        let mut scratch = self.scratch[index].lock().expect("nonce scratch lock");
        scratch.fill(0);
        engine
            .read(
                &target.session_id,
                &[target.nonce_address],
                &[scratch.as_mut_ptr() as u64],
                &[NONCE_BYTES as u64],
            )
            .map_err(|e| NativeFailure::Unfenced(e.to_string()))?;
        if scratch.as_slice() != target.allocation_id.as_bytes() {
            return Err(NativeFailure::NotSubmitted(
                "retired Decode Ready destination allocation".into(),
            ));
        }
        Ok(())
    }
}

struct NonceLease {
    pool: Arc<NoncePool>,
    index: usize,
    address: u64,
}
impl Drop for NonceLease {
    fn drop(&mut self) {
        let mut slots = self
            .pool
            .published
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slots.words[self.index].fill(0);
        slots.free.push(self.index);
    }
}

/// Identity used from exclusive claim through write retirement.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffId {
    /// Frontend logical request id.
    pub rid: String,
    /// Frontend attempt.
    pub request_generation: u64,
    /// Landing replica incarnation.
    pub landing_id: String,
    /// Native source allocation generation.
    pub residency_id: u64,
    /// Publication of this resident request.
    pub ready_generation: u64,
    /// Unique claim issued by the source.
    pub claim_id: String,
    /// Execution replica incarnation.
    pub executor_id: String,
    /// Native destination allocation generation.
    pub reservation_id: u64,
}

/// A diagnostic category, never a control-policy selector.
#[derive(Clone, Copy, Debug)]
pub enum ControlMessageKind {
    /// Query whether a peer offers Ready work.
    Probe,
    /// Notify a peer that Ready requests are available.
    Available,
    /// Request an offered residency and its manifest.
    Describe,
    /// Return the source manifest and recovery metadata.
    Description,
    /// Request an exclusive claim using a target reservation.
    Claim,
    /// Report that the claimed payload copy completed.
    Copied,
    /// Report acceptance of the imported handoff.
    Accepted,
    /// Report release of the handoff resources.
    Released,
    /// Cancel the exact handoff attempt.
    Cancel,
    /// Confirm the exclusive source claim.
    ClaimGranted,
    /// Ask a described target to retire its preparation.
    PreparationRevoke,
    /// Return the target preparation retirement proof.
    PreparationReleased,
    /// Confirm that the source observed the preparation proof.
    PreparationConfirmed,
    /// Positive native peer endpoint retirement and fresh-incarnation discovery.
    PeerDraining,
    /// Confirm the peer endpoint is quiescent.
    PeerQuiescent,
    /// Declare endpoint closure after the resource fence.
    PeerClosing,
    /// Acknowledge the remote endpoint closure.
    PeerClosed,
    /// Report that peer endpoint cleanup remains necessary.
    PeerNeedsCleanup,
    /// Challenge a newly observed peer incarnation.
    PeerChallenge,
    /// Answer a peer incarnation challenge.
    PeerPresent,
    /// Raw authenticated transport tests do not contain a coordinator envelope.
    Unclassified,
}

impl ControlMessageKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Probe => "Probe",
            Self::Available => "Available",
            Self::Describe => "Describe",
            Self::Description => "Description",
            Self::Claim => "Claim",
            Self::Copied => "Copied",
            Self::Accepted => "Accepted",
            Self::Released => "Released",
            Self::Cancel => "Cancel",
            Self::ClaimGranted => "ClaimGranted",
            Self::PreparationRevoke => "PreparationRevoke",
            Self::PreparationReleased => "PreparationReleased",
            Self::PreparationConfirmed => "PreparationConfirmed",
            Self::PeerDraining => "PeerDraining",
            Self::PeerQuiescent => "PeerQuiescent",
            Self::PeerClosing => "PeerClosing",
            Self::PeerClosed => "PeerClosed",
            Self::PeerNeedsCleanup => "PeerNeedsCleanup",
            Self::PeerChallenge => "PeerChallenge",
            Self::PeerPresent => "PeerPresent",
            Self::Unclassified => "Unclassified",
        }
    }
}

/// The request identity already known to the control-message producer.
#[derive(Clone, Debug)]
pub enum ControlOperationIdentity {
    /// An availability query without a selected request.
    Query {
        /// Query or preparation generation carried by the control message.
        epoch: u64,
    },
    /// A candidate residency returned for an availability query.
    Offer {
        /// Query or preparation generation carried by the control message.
        epoch: u64,
        /// External request ID of the described residency.
        rid: String,
        /// Immutable frontend attempt identity.
        request_generation: u64,
        /// Native admission on the landing replica.
        residency_id: u64,
        /// Ready publication revision of this residency.
        ready_generation: u64,
    },
    /// The complete immutable execution claim.
    Handoff(HandoffId),
    /// A described target whose preparation must retire.
    Preparation {
        /// Query or preparation generation carried by the control message.
        epoch: u64,
        /// External request ID of the described residency.
        rid: String,
        /// Immutable frontend attempt identity.
        request_generation: u64,
        /// Native admission on the landing replica.
        residency_id: u64,
        /// Ready publication revision of this residency.
        ready_generation: u64,
        /// Incarnation of the landing replica.
        landing_id: String,
        /// Incarnation of the described target replica.
        target_id: String,
        /// Original request deadline, in Unix milliseconds.
        deadline_unix_ms: u64,
    },
    /// Peer lifecycle messages are bound by exact sender and recipient incarnations.
    PeerLifecycle {
        /// Fresh challenge echoed by an incarnation discovery response.
        challenge: Option<u64>,
    },
    /// This transport operation has no parsed coordinator payload.
    Unclassified,
}

/// The authenticated sender incarnation and its advertised control socket.
#[derive(Clone, Debug)]
pub struct ControlNodeIdentity {
    /// Fresh incarnation of the control replica.
    pub instance: String,
    /// Advertised host of the control socket.
    pub host: String,
    /// Advertised port of the control socket.
    pub port: u16,
}

/// Immutable diagnostic metadata moves with the queued message, not with a task span.
/// It contains no key, authentication tag, payload or native resource owner.
#[derive(Clone, Debug)]
pub struct ControlMessageIdentity {
    /// Diagnostic category of the queued control message.
    pub kind: ControlMessageKind,
    /// Immutable identity of the producing control endpoint.
    pub sender: ControlNodeIdentity,
    /// Exact intended recipient incarnation, when known.
    pub recipient_instance: Option<String>,
    /// Query, residency or handoff identity carried by the message.
    pub operation: ControlOperationIdentity,
    /// SHA256 of the serialized payload before its authentication wrapper.
    pub payload_sha256: String,
}

impl ControlMessageIdentity {
    /// Fingerprint the serialized envelope before its authentication wrapper.
    pub fn new(
        kind: ControlMessageKind,
        sender: ControlNodeIdentity,
        recipient_instance: Option<String>,
        operation: ControlOperationIdentity,
        payload: &[u8],
    ) -> Self {
        let payload_sha256 = Self::digest_payload(payload);
        Self {
            kind,
            sender,
            recipient_instance,
            operation,
            payload_sha256,
        }
    }

    /// Return the lowercase SHA256 fingerprint of the coordinator payload.
    pub fn digest_payload(payload: &[u8]) -> String {
        ring::digest::digest(&ring::digest::SHA256, payload)
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub(crate) fn epoch(&self) -> Option<u64> {
        match &self.operation {
            ControlOperationIdentity::Query { epoch }
            | ControlOperationIdentity::Offer { epoch, .. }
            | ControlOperationIdentity::Preparation { epoch, .. } => Some(*epoch),
            _ => None,
        }
    }
    pub(crate) fn handoff(&self) -> Option<&HandoffId> {
        match &self.operation {
            ControlOperationIdentity::Handoff(id) => Some(id),
            _ => None,
        }
    }
    pub(crate) fn rid(&self) -> Option<&str> {
        match &self.operation {
            ControlOperationIdentity::Offer { rid, .. }
            | ControlOperationIdentity::Preparation { rid, .. } => Some(rid),
            ControlOperationIdentity::Handoff(id) => Some(&id.rid),
            _ => None,
        }
    }
    pub(crate) fn request_generation(&self) -> Option<u64> {
        match &self.operation {
            ControlOperationIdentity::Offer {
                request_generation, ..
            }
            | ControlOperationIdentity::Preparation {
                request_generation, ..
            } => Some(*request_generation),
            ControlOperationIdentity::Handoff(id) => Some(id.request_generation),
            _ => None,
        }
    }
    pub(crate) fn ready_generation(&self) -> Option<u64> {
        match &self.operation {
            ControlOperationIdentity::Offer {
                ready_generation, ..
            }
            | ControlOperationIdentity::Preparation {
                ready_generation, ..
            } => Some(*ready_generation),
            ControlOperationIdentity::Handoff(id) => Some(id.ready_generation),
            _ => None,
        }
    }
    pub(crate) fn residency_id(&self) -> Option<u64> {
        match &self.operation {
            ControlOperationIdentity::Offer { residency_id, .. }
            | ControlOperationIdentity::Preparation { residency_id, .. } => Some(*residency_id),
            ControlOperationIdentity::Handoff(id) => Some(id.residency_id),
            _ => None,
        }
    }

    pub(crate) fn preparation(&self) -> Option<(&str, &str, u64)> {
        match &self.operation {
            ControlOperationIdentity::Preparation {
                landing_id,
                target_id,
                deadline_unix_ms,
                ..
            } => Some((landing_id, target_id, *deadline_unix_ms)),
            _ => None,
        }
    }

    /// Record only the envelope validation gate, not native application or delivery ACK.
    pub fn record_received(&self, receiver_instance: &str, outcome: &str) {
        let claim = self.handoff();
        let preparation = self.preparation();
        tracing::debug!(
            event = "pd_control_receive",
            scope = "envelope_gate_only",
            receiver_pid = std::process::id(),
            receiver_instance,
            outcome,
            message_kind = self.kind.as_str(),
            sender_instance = self.sender.instance,
            sender_host = self.sender.host,
            sender_port = self.sender.port,
            recipient_instance = self.recipient_instance.as_deref(),
            payload_sha256 = self.payload_sha256,
            query_epoch = self.epoch(),
            rid = self.rid(),
            request_generation = self.request_generation(),
            ready_generation = self.ready_generation(),
            residency_id = self.residency_id(),
            claim_id = claim.map(|id| id.claim_id.as_str()),
            landing_id = claim.map(|id| id.landing_id.as_str()),
            executor_id = claim.map(|id| id.executor_id.as_str()),
            reservation_id = claim.map(|id| id.reservation_id),
            preparation_landing_id = preparation.map(|value| value.0),
            preparation_target_id = preparation.map(|value| value.1),
            preparation_deadline_unix_ms = preparation.map(|value| value.2),
            "Ready control envelope observed"
        );
    }
}

/// CPU continuation for a text-only, first decode. The caller checks that
/// the original input used the negotiated execution features. Position-keyed
/// sampling resumes from the original request identity, seed and KV frontier.
/// A grammar matcher is rebuilt from the original constraint and advances once
/// for the bootstrap token; no process-local matcher handle crosses the wire.
/// Detokenization and the already delivered prefix belong to the frontend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyResume {
    /// Original normalized ingress, including the sampling and stop options.
    pub request: Vec<u8>,
    /// Tokens covered by KV. The sampled token is outside this range.
    pub prompt_ids: Vec<i32>,
    /// The only generated token; fed as input at position prompt_ids.len().
    pub bootstrap_token: i32,
    /// Original total output allowance, including the bootstrap token.
    pub max_new_tokens: u32,
    /// Actual prompt cache reuse reported by P.
    pub cached_tokens: u32,
    /// P's final delivered output sequence number.
    pub prefix_end_seq: u64,
    /// First sequence number the consumer may emit.
    pub next_output_seq: u64,
    /// Original frontend deadline, in milliseconds since the Unix epoch.
    pub deadline_unix_ms: u64,
    /// Opaque route to the frontend's final result channel.
    pub reply_route: Vec<u8>,
    /// Serving weights, tokenizer and model state identity.
    pub fingerprint: String,
}

impl ReadyResume {
    /// Check progress and size bounds before claiming a supported request.
    pub fn validate(&self, now_unix_ms: u64, expected_fingerprint: &str) -> Result<(), String> {
        if self.fingerprint.is_empty() || self.fingerprint != expected_fingerprint {
            return Err("Decode Ready model and tokenizer fingerprints differ".into());
        }
        if self.request.is_empty()
            || self.reply_route.is_empty()
            || self.request.len() > MAX_CONTROL_BYTES
            || self.reply_route.len() > 64 << 10
            || self.deadline_unix_ms <= now_unix_ms
        {
            return Err(
                "Decode Ready continuation lacks a bounded live request or result route".into(),
            );
        }
        if self.prompt_ids.is_empty()
            || self.prompt_ids.len() > MAX_CONTROL_BYTES / 4
            || self.prompt_ids.iter().any(|&id| id < 0)
            || self.bootstrap_token < 0
            || self.max_new_tokens < 2
            || self.cached_tokens as usize > self.prompt_ids.len()
            || self.prefix_end_seq.checked_add(1) != Some(self.next_output_seq)
        {
            return Err("invalid first-decode continuation boundary".into());
        }
        Ok(())
    }
}

/// One cache shard of the source residency or target reservation. The
/// allocation nonce changes even if a new request receives the same pages.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyShard {
    /// Request which owns these pages.
    pub rid: String,
    /// Only an import reservation may be used as a write destination.
    pub destination: bool,
    /// The operation and registered nonce word of a target reservation.
    pub claim: Option<HandoffId>,
    /// Zero for a source shard, a registered CPU nonce address at the target.
    pub nonce_address: u64,
    /// Pool-authenticated descriptor issued after the native allocation fence.
    pub signature: [u8; 32],
    /// Negotiated native transfer protocol.
    pub version: u16,
    /// Unique admission of this shard.
    pub allocation_id: String,
    /// Incarnation independent of network address.
    pub cache_id: String,
    /// Mooncake target segment.
    pub session_id: String,
    /// Rank within the attention TP group.
    pub tp_rank: i64,
    /// Size of this attention TP group.
    pub tp_size: i64,
    /// Registered arena base.
    pub arena_base: u64,
    /// Cache contract, including actual field landing addresses.
    pub layout: String,
    /// Complete native block ids in logical order.
    pub manifest: String,
}

impl ReadyShard {
    fn signature_input(&self) -> Result<Vec<u8>, String> {
        // Sign exactly the issued contract. Removing the signature from its
        // own input avoids a second representation of the native fields.
        let mut descriptor = self.clone();
        descriptor.signature = [0; 32];
        serde_json::to_vec(&descriptor).map_err(|e| e.to_string())
    }

    fn verify(&self, key: &ControlKey) -> Result<(), String> {
        hmac::verify(&key.descriptor, &self.signature_input()?, &self.signature)
            .map_err(|_| "Decode Ready descriptor authentication failed".into())
    }

    fn parse(&self) -> Result<(Contract, Manifest), String> {
        if self.version != VERSION
            || self.allocation_id.is_empty()
            || self.cache_id.is_empty()
            || self.session_id.is_empty()
            || !(0..self.tp_size).contains(&self.tp_rank)
        {
            return Err("invalid Decode Ready shard identity or version".into());
        }
        let layout = Contract::from_wire(self.layout.as_bytes()).map_err(|e| e.0)?;
        check_layout(&layout)?;
        let manifest = Manifest::from_wire(self.manifest.as_bytes()).map_err(|e| e.0)?;
        if manifest.prefix_len != 0
            || manifest.state_prefix_cached
            || !(1..=i64::from(i32::MAX)).contains(&manifest.prompt_len)
        {
            return Err("Decode Ready requires a complete native prompt manifest".into());
        }
        // The legacy P/D decoder accepts some loose JSON forms. Ready only
        // accepts its own canonical, complete manifest.
        if manifest.to_wire().map_err(|e| e.0)? != self.manifest.as_bytes() {
            return Err("malformed or unknown Decode Ready manifest fields".into());
        }
        // Validate block counts before invoking the generic manifest checker,
        // which enumerates logical slots. A tiny malformed manifest must not
        // cause an allocation based on an untrusted prompt length.
        if manifest.groups.len() != layout.group_specs.len() {
            return Err("Decode Ready group count mismatch".into());
        }
        for (group, spec) in manifest.groups.iter().zip(&layout.group_specs) {
            let blocks =
                logical_slot_count(spec, 0, manifest.prompt_len, false).map_err(|e| e.0)?;
            if group.block_ids.len() != blocks {
                return Err("incomplete Decode Ready block coverage".into());
            }
        }
        validate_manifest(&manifest, &layout, "Decode Ready").map_err(|e| e.0)?;
        Ok((layout, manifest))
    }

    fn copies(&self, target: &Self) -> Result<(Vec<Copy>, u64), String> {
        if self.destination
            || !target.destination
            || self.rid != target.rid
            || (self.tp_size, self.tp_rank) != (target.tp_size, target.tp_rank)
            || self.cache_id == target.cache_id
            || self.session_id == target.session_id
        {
            return Err("Decode Ready requires distinct caches and matching TP shards".into());
        }
        let (source_layout, source) = self.parse()?;
        let (target_layout, destination) = target.parse()?;
        validate_peer(&source_layout, &target_layout).map_err(|e| e.0)?;
        for field in &source_layout.plan.fields {
            let peer_field = target_layout.field(&field.field_id).map_err(|e| e.0)?;
            if field.shape != peer_field.shape {
                return Err("Decode Ready local TP field shapes differ".into());
            }
        }
        if source.prompt_len != destination.prompt_len {
            return Err("Decode Ready prompt boundaries differ".into());
        }
        for group in &destination.groups {
            let unique: HashSet<_> = group.block_ids.iter().collect();
            if unique.len() != group.block_ids.len() {
                return Err("Decode Ready destination contains aliased writable blocks".into());
            }
        }
        let transfer = Transfer {
            layout: &source_layout,
            arena_base: self.arena_base,
            destination_base: target.arena_base,
            destination_tp_rank: target.tp_rank,
            destination_layout: &target_layout,
            source: Source::Manifest(&source),
            destination: &destination,
            fragments: &[],
            owner_filters: &Default::default(),
        };
        let mut batches = transfer.copies(&[None]).map_err(|e| e.0)?;
        let copies = batches.pop().ok_or("missing Decode Ready copy plan")?;
        let bytes = copies
            .iter()
            .try_fold(0u64, |sum, copy| sum.checked_add(copy.bytes()))
            .ok_or("Decode Ready size overflow")?;
        if bytes == 0 {
            return Err("empty Decode Ready cache transfer".into());
        }
        Ok((copies, bytes))
    }

    /// Validate complete logical coverage and native shard layout before
    /// binding a claim, and return the actual payload size in bytes.
    pub fn validate_peer(&self, peer: &Self) -> Result<u64, String> {
        self.copies(peer).map(|(_, bytes)| bytes)
    }
}

fn authenticated_shards(
    key: &ControlKey,
    source: &ReadyShard,
    destination: &ReadyShard,
    id: &HandoffId,
) -> Result<(), String> {
    if id.rid != source.rid
        || destination.claim.as_ref() != Some(id)
        || destination.nonce_address == 0
        || source.claim.is_some()
        || source.nonce_address != 0
    {
        return Err("Decode Ready descriptors do not match the claim".into());
    }
    source.verify(key)?;
    destination.verify(key)
}

pub(super) fn check_layout(layout: &Contract) -> Result<(), String> {
    if layout.group_specs.is_empty()
        || layout.group_specs.iter().any(|g| {
            !matches!(
                (g.attn_kind.as_str(), g.transfer_policy.as_deref()),
                ("full_history" | "sliding_window", Some("full_suffix"))
                    | ("state", Some("latest_snapshot"))
            ) || g.shard_count != 1
        })
    {
        return Err(
            "Decode Ready requires unsharded retained history or live snapshot groups".into(),
        );
    }
    Ok(())
}

/// A synchronous native WRITE returned. The result and rank belong to this
/// exact claim, never to a subsequent occupancy of its slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteReceipt {
    /// Claim and reservation of this transfer.
    pub operation: HandoffId,
    /// Local TP rank.
    pub tp_rank: i64,
    /// Bytes in the native plan (successful bytes only on Ok).
    pub bytes: u64,
    /// Every native access retired, or no I/O was submitted. False keeps both grants pinned.
    pub retired: bool,
    /// Native transfer result.
    pub result: Result<(), String>,
}

/// The scheduling loop's interface to native D→D cache transfer.
pub trait ReadyTransport {
    /// Local queued and in-flight authenticated control sends for this endpoint.
    /// A clear counter is not a remote delivery acknowledgement.
    fn control_pending(&self, host: &str, port: u16) -> bool;
    /// Track the actual local write result for a peer endpoint barrier.
    fn send_control_tracked(
        &self,
        host: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<ControlSendTicket, String>;
    /// Track full block mappings when a normal P→D request is admitted.
    fn track_landing(&mut self, rid: &str) -> Result<(), String>;
    /// Route this native receive reservation to D→D, with no P bootstrap.
    fn begin_import(&mut self, id: &HandoffId) -> Result<(), String>;
    /// Target receives whose device zero fence has completed, once per slot.
    fn take_import_slots(&mut self) -> Vec<(String, i32, ReadyShard)>;
    /// Full shard of a request after its P→D transfer completed.
    fn landed_shard(&self, rid: &str) -> Option<ReadyShard>;
    /// Retire the mapping when distributed cancellation or completion has
    /// fenced every writer. An executing local job keeps its pin until return.
    fn forget_ready(&mut self, rid: &str);
    /// Native residency, write or nonce grant still owned by this exact request.
    fn request_retirement_pending(&self, rid: &str) -> bool;
    /// Validate authenticated native layouts and a specific target reservation
    /// before the destination requests the exclusive claim.
    fn validate_shards(
        &self,
        source: &ReadyShard,
        destination: &ReadyShard,
        id: &HandoffId,
    ) -> Result<u64, String>;
    /// Current configured task limit and occupied reservations, including quarantined DMA.
    fn write_capacity(&self) -> (usize, usize);
    /// Reserve one native writer before the exclusive scheduler claim.
    fn reserve_write(&mut self, operation: &HandoffId) -> Result<WritePermit, String>;
    /// Reserve and submit for callers that do not own a scheduler claim.
    fn start_write(
        &mut self,
        operation: HandoffId,
        source: ReadyShard,
        destination: ReadyShard,
        max_bytes: u64,
    ) -> Result<(), String> {
        let permit = self.reserve_write(&operation)?;
        self.start_reserved_write(permit, operation, source, destination, max_bytes)
    }
    /// Consume a pre-claim reservation. Err means no I/O was queued.
    fn start_reserved_write(
        &mut self,
        permit: WritePermit,
        operation: HandoffId,
        source: ReadyShard,
        destination: ReadyShard,
        max_bytes: u64,
    ) -> Result<(), String>;
    /// Retired rank-local writes.
    fn poll_writes(&mut self) -> Vec<WriteReceipt>;
    /// Reachable Decode status/control socket.
    fn control_address(&self) -> (String, u16);
    /// Enqueue a bounded versioned coordinator message.
    fn send_control(
        &self,
        host: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<(), String>;
    /// Incoming coordinator messages, in receive order.
    fn poll_control(&mut self) -> Vec<Vec<u8>>;
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Role {
    Landing,
    Import,
}

struct Residency {
    role: Role,
    allocation_id: String,
    target: Option<(HandoffId, NonceLease)>,
    shard: Option<(i32, ReadyShard)>,
    available: bool,
    write: Option<SubmittedWrite>,
    forget_after_write: bool,
}

struct SubmittedWrite {
    operation: HandoffId,
    destination: ReadyShard,
    receipt: Option<WriteReceipt>,
    replay_receipt: bool,
}

#[derive(Default)]
pub(super) struct Residencies {
    records: BTreeMap<String, Residency>,
}

impl Residencies {
    pub(super) fn admission_blocked(&self) -> bool {
        self.records.values().any(|row| {
            row.write.as_ref().is_some_and(|write| {
                write
                    .receipt
                    .as_ref()
                    .is_some_and(|receipt| !receipt.retired)
            })
        })
    }

    pub(super) fn pins_registration(&self) -> bool {
        !self.records.is_empty()
    }

    pub(super) fn pins_revocation(&self) -> bool {
        self.records.values().any(|row| match row.role {
            // A landing still waiting for P may itself need the existing
            // transport revocation to retire a failed producer.
            Role::Landing => row.available,
            Role::Import => row.shard.is_some(),
        })
    }

    pub(super) fn landed(&mut self, rid: &str) {
        if let Some(row) = self.records.get_mut(rid) {
            row.available = true;
        }
    }
}

#[derive(Default)]
struct Messages {
    frames: VecDeque<Bytes>,
    bytes: usize,
}

pub(crate) struct Inbox {
    key: ControlKey,
    messages: Mutex<Messages>,
}

impl Inbox {
    pub(crate) fn new(key: ControlKey) -> Self {
        Self {
            key,
            messages: Mutex::new(Messages::default()),
        }
    }

    pub(crate) fn receive(&self, frames: &[Bytes]) {
        let Some(payload) = self.key.open_control(frames) else {
            tracing::debug!(
                event = "pd_control_auth_rejected",
                receiver_pid = std::process::id(),
                frame_count = frames.len(),
                "Ready control authentication rejected"
            );
            return;
        };
        if tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                event = "pd_control_authenticated",
                receiver_pid = std::process::id(),
                payload_sha256 = ControlMessageIdentity::digest_payload(&payload),
                "Ready control authenticated before inbox admission"
            );
        }
        let mut messages = self.messages.lock().expect("Ready inbox lock");
        if messages.frames.len() >= MAX_RECORDS || messages.bytes + payload.len() > MAX_INBOX_BYTES
        {
            return;
        }
        messages.bytes += payload.len();
        messages.frames.push_back(payload);
    }

    fn drain(&self) -> Vec<Vec<u8>> {
        let mut messages = self.messages.lock().expect("Ready inbox lock");
        let frames = std::mem::take(&mut messages.frames);
        messages.bytes = 0;
        drop(messages);
        frames.into_iter().map(|frame| frame.to_vec()).collect()
    }
}

pub(crate) fn is_control(frames: &[Bytes]) -> bool {
    frames.first().is_some_and(|f| f.as_ref() == CONTROL_TAG)
}

impl Shared {
    pub(super) fn capture_ready_row(
        &self,
        rid: &str,
        rows: &BatchRows,
        index: usize,
    ) -> Result<bool, String> {
        let mut state = self.state();
        if state.revoking && state.ready.records.contains_key(rid) {
            return Err("the Decode cache is being replaced during admission".into());
        }
        let cache_id = state.cache_id.clone();
        let Some(entry) = state.ready.records.get_mut(rid) else {
            return Ok(false);
        };
        let importing = entry.role == Role::Import;
        if importing && (rows.extend_prefix_lens[index] != 0 || rows.state_prefix_cached[index]) {
            return Err("Decode Ready import requires private destination blocks".into());
        }
        let manifest = build_manifest(
            &rows.tables,
            &self.layout,
            index,
            0,
            i64::from(rows.prefill_lengths[index]),
            false,
        )
        .map_err(|e| e.0)?
        .to_wire()
        .map_err(|e| e.0)?;
        let mut shard = ReadyShard {
            claim: entry.target.as_ref().map(|(id, _)| id.clone()),
            nonce_address: entry.target.as_ref().map_or(0, |(_, nonce)| nonce.address),
            rid: rid.to_owned(),
            destination: importing,
            signature: [0; 32],
            version: VERSION,
            allocation_id: entry.allocation_id.clone(),
            cache_id,
            session_id: self.transport.session_id(),
            tp_rank: self.tp_rank,
            tp_size: self.tp_size,
            arena_base: self.arena_base,
            layout: std::str::from_utf8(&self.layout_wire)
                .map_err(|e| e.to_string())?
                .into(),
            manifest: String::from_utf8(manifest).map_err(|e| e.to_string())?,
        };
        let key = self
            .ready_control_key
            .as_ref()
            .ok_or("Decode Ready is disabled")?;
        let sig = hmac::sign(&key.descriptor, &shard.signature_input()?);
        shard.signature.copy_from_slice(sig.as_ref());
        if entry.shard.is_some() {
            return Err("Decode Ready reservation already has a native block mapping".into());
        }
        entry.shard = Some((rows.request_pool_indices[index], shard));
        entry.available = importing;
        Ok(importing)
    }
}

#[derive(Default)]
pub(super) struct Writes(HashMap<HandoffId, WriteJob>);

enum NativeFailure {
    // The payload was never submitted and the nonce probe is retired.
    NotSubmitted(String),
    // An error status alone provides no remote DMA retirement fence.
    Unfenced(String),
}
struct WriteJob {
    started: std::time::Instant,
    worker: Option<JoinHandle<WriteReceipt>>,
    _permit: WritePermit,
    bytes: u64,
}

impl Drop for Writes {
    fn drop(&mut self) {
        for (_, job) in self.0.drain() {
            if let Some(worker) = job.worker {
                let _ = worker.join();
            }
        }
    }
}

impl DecodePeer {
    fn track_ready_role(
        &mut self,
        rid: &str,
        role: Role,
        claim: Option<&HandoffId>,
    ) -> Result<(), String> {
        self.shared
            .ready_control_key
            .as_ref()
            .ok_or("Decode Ready is disabled")?;
        check_layout(&self.shared.layout)?;
        let mut state = self.shared.state();
        if rid.is_empty()
            || state.revoking
            || state.revocation_unfenced
            || state.ready.admission_blocked()
        {
            return Err("invalid request id or unavailable Decode cache".into());
        }
        if state.ready.records.contains_key(rid) {
            return Err("duplicate Decode Ready request id".into());
        }
        if state.ready.records.len() >= MAX_RECORDS {
            return Err("Decode Ready transport record limit".into());
        }
        let allocation_id = crate::new_instance_id().map_err(|e| e.to_string())?;
        let target = claim
            .map(|id| {
                let pool = self
                    .shared
                    .transport
                    .ready_nonces
                    .as_ref()
                    .ok_or("Decode Ready is disabled")?;
                Ok::<_, String>((id.clone(), pool.reserve(&allocation_id)?))
            })
            .transpose()?;
        state.ready.records.insert(
            rid.into(),
            Residency {
                role,
                allocation_id,
                target,
                shard: None,
                available: false,
                write: None,
                forget_after_write: false,
            },
        );
        Ok(())
    }
}

impl ReadyTransport for DecodePeer {
    fn control_pending(&self, host: &str, port: u16) -> bool {
        self.shared.transport.sockets.control_pending(host, port)
    }
    fn send_control_tracked(
        &self,
        host: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<ControlSendTicket, String> {
        if payload.is_empty() || payload.len() > MAX_CONTROL_BYTES {
            return Err("invalid Decode Ready control frame size".into());
        }
        self.shared
            .transport
            .sockets
            .send_control_tracked(
                host,
                port,
                self.shared
                    .ready_control_key
                    .as_ref()
                    .ok_or("Decode Ready is disabled")?
                    .seal_control(payload),
                identity,
            )
            .map_err(|error| error.to_string())
    }
    fn track_landing(&mut self, rid: &str) -> Result<(), String> {
        self.track_ready_role(rid, Role::Landing, None)
    }
    fn begin_import(&mut self, id: &HandoffId) -> Result<(), String> {
        self.track_ready_role(&id.rid, Role::Import, Some(id))
    }
    fn landed_shard(&self, rid: &str) -> Option<ReadyShard> {
        let state = self.shared.state();
        let entry = state.ready.records.get(rid)?;
        if entry.role == Role::Landing && entry.available {
            entry.shard.as_ref().map(|(_, s)| s.clone())
        } else {
            None
        }
    }
    fn take_import_slots(&mut self) -> Vec<(String, i32, ReadyShard)> {
        self.shared
            .state()
            .ready
            .records
            .iter_mut()
            .filter_map(|(rid, entry)| {
                if entry.role != Role::Import || !entry.available {
                    return None;
                }
                let (slot, shard) = entry.shard.as_ref()?;
                entry.available = false;
                Some((rid.clone(), *slot, shard.clone()))
            })
            .collect()
    }
    fn forget_ready(&mut self, rid: &str) {
        let mut state = self.shared.state();
        if let Some(row) = state.ready.records.get_mut(rid) {
            if row
                .write
                .as_ref()
                .is_some_and(|write| !write.receipt.as_ref().is_some_and(|r| r.retired))
            {
                row.forget_after_write = true;
                return;
            }
        }
        state.ready.records.remove(rid);
    }
    fn request_retirement_pending(&self, rid: &str) -> bool {
        self.shared.state().ready.records.contains_key(rid)
    }
    fn validate_shards(
        &self,
        source: &ReadyShard,
        destination: &ReadyShard,
        id: &HandoffId,
    ) -> Result<u64, String> {
        let key = self
            .shared
            .ready_control_key
            .as_ref()
            .ok_or("Decode Ready is disabled")?;
        authenticated_shards(key, source, destination, id)?;
        source.validate_peer(destination)
    }

    fn write_capacity(&self) -> (usize, usize) {
        self.shared
            .transport
            .ready_nonces
            .as_ref()
            .expect("Ready enabled")
            .writers
            .status()
    }

    fn reserve_write(&mut self, operation: &HandoffId) -> Result<WritePermit, String> {
        let state = self.shared.state();
        if state.revoking || state.revocation_unfenced || state.ready.admission_blocked() {
            return Err("Decode Ready transport retirement is unconfirmed".into());
        }
        self.shared
            .transport
            .ready_nonces
            .as_ref()
            .ok_or("Decode Ready is disabled")?
            .writers
            .reserve(operation)
    }

    fn start_reserved_write(
        &mut self,
        permit: WritePermit,
        operation: HandoffId,
        source: ReadyShard,
        destination: ReadyShard,
        max_bytes: u64,
    ) -> Result<(), String> {
        let pool = self
            .shared
            .transport
            .ready_nonces
            .as_ref()
            .ok_or("Decode Ready is disabled")?;
        if permit.operation != operation || !Arc::ptr_eq(&permit.capacity, &pool.writers) {
            return Err("Decode Ready writer reservation does not match this claim".into());
        }
        let scratch_index = permit.index;
        if operation.claim_id.is_empty()
            || operation.executor_id.is_empty()
            || operation.landing_id.is_empty()
            || operation.executor_id == operation.landing_id
        {
            return Err("Decode Ready WRITE lacks a distinct claimed executor".into());
        }
        let key = self
            .shared
            .ready_control_key
            .as_ref()
            .ok_or("Decode Ready is disabled")?;
        authenticated_shards(key, &source, &destination, &operation)?;
        let (copies, bytes) = source.copies(&destination)?;
        if bytes > max_bytes {
            return Err("Decode Ready write byte limit".into());
        }
        let mut state = self.shared.state();
        if state.revoking || source.cache_id != state.cache_id {
            return Err("stale Decode Ready source cache".into());
        }
        let row = state
            .ready
            .records
            .get_mut(&operation.rid)
            .ok_or("unknown Decode Ready residency")?;
        if row.role != Role::Landing
            || !row.available
            || row.shard.as_ref().map(|(_, s)| s) != Some(&source)
        {
            return Err("stale or incomplete Decode Ready source residency".into());
        }
        if let Some(submitted) = &mut row.write {
            if submitted.operation != operation || submitted.destination != destination {
                return Err(
                    "the residency already belongs to a different Decode Ready write".into(),
                );
            }
            submitted.replay_receipt = submitted.receipt.is_some();
            return Ok(());
        }
        if self
            .ready_writes
            .0
            .values()
            .try_fold(bytes, |sum, job| sum.checked_add(job.bytes))
            .is_none_or(|total| total > max_bytes)
        {
            return Err("Decode Ready in-flight byte limit".into());
        }
        let shared = self.shared.clone();
        let op = operation.clone();
        let target = destination.clone();
        let started = std::time::Instant::now();
        let job = thread::Builder::new()
            .name("ts-ready-write".into())
            .spawn(move || {
                let attempted = (|| {
                    let transport = &shared.transport;
                    let engine = transport
                        .cache_engine(&target.session_id, &target.cache_id)
                        .map_err(|e| NativeFailure::NotSubmitted(e.to_string()))?;
                    transport
                        .ready_nonces
                        .as_ref()
                        .expect("configured nonce pool")
                        .verify(&engine, &target, scratch_index)?;
                    crate::Transport::write_on_engine(&engine, &target.session_id, &copies)
                        .map_err(|e| NativeFailure::Unfenced(e.to_string()))
                })();
                let (result, retired) = match attempted {
                    Ok(()) => (Ok(()), true),
                    Err(NativeFailure::NotSubmitted(e)) => (Err(e), true),
                    Err(NativeFailure::Unfenced(e)) => (Err(e), false),
                };
                WriteReceipt {
                    operation: op,
                    tp_rank: shared.tp_rank,
                    retired,
                    bytes,
                    result,
                }
            })
            .map_err(|e| e.to_string())?;
        row.write = Some(SubmittedWrite {
            operation: operation.clone(),
            destination,
            receipt: None,
            replay_receipt: false,
        });
        self.ready_writes.0.insert(
            operation,
            WriteJob {
                started,
                worker: Some(job),
                _permit: permit,
                bytes,
            },
        );
        Ok(())
    }
    fn poll_writes(&mut self) -> Vec<WriteReceipt> {
        let retired: Vec<_> = self
            .ready_writes
            .0
            .iter()
            .filter(|(_, job)| {
                job.worker
                    .as_ref()
                    .is_some_and(|worker| worker.is_finished())
            })
            .map(|(id, _)| id.clone())
            .collect();
        let mut state = self.shared.state();
        let mut receipts: Vec<_> = state
            .ready
            .records
            .values_mut()
            .filter_map(|row| {
                let write = row.write.as_mut()?;
                if std::mem::take(&mut write.replay_receipt) {
                    write.receipt.clone()
                } else {
                    None
                }
            })
            .collect();
        for id in retired {
            let job = self.ready_writes.0.get_mut(&id).expect("finished job");
            let worker = job.worker.take().expect("finished worker");
            let receipt = worker.join().unwrap_or_else(|_| WriteReceipt {
                operation: id.clone(),
                tp_rank: self.shared.tp_rank,
                bytes: job.bytes,
                result: Err("Decode Ready worker panicked".into()),
                retired: false,
            });
            if let Some(metrics) = &self.shared.metrics {
                let outcome = match (receipt.retired, receipt.result.is_ok()) {
                    (false, _) => ts_metrics::WriteOutcome::Quarantined,
                    (true, false) => ts_metrics::WriteOutcome::Failed,
                    (true, true) => ts_metrics::WriteOutcome::Success,
                };
                metrics.record_ready_write(
                    outcome,
                    receipt.bytes,
                    job.started.elapsed().as_secs_f64(),
                );
            }
            let row = state
                .ready
                .records
                .get_mut(&id.rid)
                .expect("the worker pins its residency");
            if receipt.retired {
                self.ready_writes.0.remove(&id);
            }
            if receipt.retired && row.forget_after_write {
                state.ready.records.remove(&id.rid);
            } else {
                row.write.as_mut().expect("submitted write").receipt = Some(receipt.clone());
            }
            receipts.push(receipt);
        }
        receipts
    }
    fn control_address(&self) -> (String, u16) {
        (self.shared.local_ip.clone(), self.port())
    }
    fn send_control(
        &self,
        host: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<(), String> {
        if payload.is_empty() || payload.len() > MAX_CONTROL_BYTES {
            return Err("invalid Decode Ready control frame size".into());
        }
        self.shared
            .transport
            .sockets
            .send_control(
                host,
                port,
                self.shared
                    .ready_control_key
                    .as_ref()
                    .ok_or("Decode Ready is disabled")?
                    .seal_control(payload),
                identity,
            )
            .map_err(|e| e.to_string())
    }
    fn poll_control(&mut self) -> Vec<Vec<u8>> {
        self.shared
            .transport
            .ready_inbox
            .as_ref()
            .map_or_else(Vec::new, |inbox| inbox.drain())
    }
}
