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

//! Request submission, routing and output streams.

use std::{
    collections::HashMap,
    future::Future,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use tokio::{
    runtime::Handle,
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
    time::timeout,
};
use tracing::{debug, warn};
use ts_wire::{
    frames::{REQUEST_ADD, REQUEST_CONTROL, REQUEST_ENCODE, REQUEST_TRY_ADD},
    output::{FinishDetails, PromptTopLogprobs, ReadyLoadReport, TopLogprobs},
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EncodeRequest, EngineOutput, EngineRequest,
    RequestOutput, StrOrList, TokenizedGenerateReqInput,
};
use zeromq::{PullSocket, RouterRecvHalf, RouterSendHalf, SocketRecv, SocketSend, ZmqMessage};

use crate::{
    config::{ClientConfig, LoadBalance, Routing},
    error::{Error, Result, StreamError},
    handshake::{self, EngineInfo},
};

/// One step of a request's output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputChunk {
    /// Ready attempt and accepted executor. The cumulative completion count
    /// is the inclusive token sequence end within this attempt.
    pub ready_output: Option<ts_wire::ReadyOutputIdentity>,
    /// Token ids generated this step.
    pub output_ids: Vec<i32>,
    /// The finish type (`"stop"`, `"length"`, `"abort"`) on the last chunk.
    pub finish_reason: Option<String>,
    /// Prompt length.
    pub prompt_tokens: i64,
    /// Tokens generated so far.
    pub completion_tokens: i64,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: i64,
    /// Reasoning tokens generated so far, excluding structural markers.
    pub reasoning_tokens: i64,
    /// Logprobs of this step's tokens; empty when not requested.
    pub output_token_logprobs: Vec<f64>,
    /// Selected tokens' cumulative probability diagnostics, parallel to
    /// logprobs; empty when diagnostics or logprobs were not requested.
    pub output_token_cumulative_probs: Vec<f64>,
    /// The finish reason in full on the last chunk (the matched token, an
    /// abort's message and codes), from an engine that sends it.
    pub finish_details: Option<FinishDetails>,
    /// Verify rounds so far, with speculative decoding.
    pub spec_verify_ct: Option<i64>,
    /// Accepted tokens per verify round once finished, with speculative
    /// decoding.
    pub accept_draft_tokens: Option<f64>,
    /// The prompt logprobs (`None` for the first position) and their
    /// tokens, in the one chunk that carries them.
    pub input_token_logprobs: Option<(Vec<Option<f64>>, Vec<i32>)>,
    /// The prompt positions' top-k alternatives, beside the prompt
    /// logprobs.
    pub input_top_logprobs: Option<PromptTopLogprobs>,
    /// This step's tokens' top-k alternatives, when requested.
    pub output_top_logprobs: Option<TopLogprobs>,
    /// Request boundaries returned once on the terminal chunk.
    pub request_timing: Option<ts_wire::RequestTiming>,
    /// Packed full-vocabulary rows aligned with output_ids.
    /// A tokenless synthetic abort chunk has no rows.
    pub output_full_vocab_topk: Vec<u8>,
}

impl OutputChunk {
    /// Consume a wire batch into `(request_id, chunk)` rows, after validating
    /// its columns. Each yielded chunk takes its request's buffers without
    /// copying them; dropping the iterator releases all unconsumed rows.
    pub fn from_batch(
        mut batch: BatchTokenIDOutSlim,
    ) -> std::result::Result<impl Iterator<Item = (String, Self)>, ts_wire::Error> {
        // Keep the borrowed view's validation and compatibility rules as
        // the single definition of a well-formed output batch.
        drop(batch.requests()?);
        // New columns must also update From<&RequestOutput> and extend
        // consuming_output_rows_preserves_columns_and_transfers_prompt_buffers.
        let rids = batch.rids.take().expect("validated request ids");
        fn take<T: Default>(column: &mut [T], i: usize) -> T {
            column.get_mut(i).map(std::mem::take).unwrap_or_default()
        }
        fn pair<A, B>(
            values: &mut [Vec<A>],
            ids: &mut [Vec<B>],
            i: usize,
        ) -> Option<(Vec<A>, Vec<B>)> {
            let (values, ids) = (values.get_mut(i)?, ids.get_mut(i)?);
            if values.is_empty() {
                None
            } else {
                Some((std::mem::take(values), std::mem::take(ids)))
            }
        }
        Ok(rids.into_iter().enumerate().map(move |(i, rid)| {
            let reason = take(&mut batch.finished_reasons, i);
            let chunk = Self {
                ready_output: take(&mut batch.ready_outputs, i),
                request_timing: take(&mut batch.request_timing, i),
                output_full_vocab_topk: take(&mut batch.output_full_vocab_topk, i).to_vec(),
                output_ids: take(&mut batch.output_ids, i),
                finish_reason: (!reason.is_empty()).then_some(reason),
                prompt_tokens: batch.prompt_tokens[i],
                completion_tokens: batch.completion_tokens[i],
                cached_tokens: batch.cached_tokens[i],
                reasoning_tokens: batch.reasoning_tokens.get(i).copied().unwrap_or(0),
                output_token_logprobs: take(&mut batch.output_token_logprobs_val, i),
                output_token_cumulative_probs: take(
                    &mut batch.output_token_cumulative_probs_val,
                    i,
                ),
                finish_details: take(&mut batch.finish_reason_details, i),
                spec_verify_ct: batch.spec_verify_ct.get(i).copied(),
                accept_draft_tokens: batch.accept_draft_tokens.get(i).copied().flatten(),
                input_token_logprobs: pair(
                    &mut batch.input_token_logprobs_val,
                    &mut batch.input_token_logprobs_idx,
                    i,
                ),
                input_top_logprobs: pair(
                    &mut batch.input_top_logprobs_val,
                    &mut batch.input_top_logprobs_idx,
                    i,
                ),
                output_top_logprobs: pair(
                    &mut batch.output_top_logprobs_val,
                    &mut batch.output_top_logprobs_idx,
                    i,
                ),
            };
            (rid, chunk)
        }))
    }
}

impl From<&RequestOutput<'_>> for OutputChunk {
    fn from(row: &RequestOutput<'_>) -> Self {
        fn owned<A: Clone, B: Clone>(pair: Option<(&[A], &[B])>) -> Option<(Vec<A>, Vec<B>)> {
            pair.map(|(a, b)| (a.to_vec(), b.to_vec()))
        }
        Self {
            ready_output: row.ready_output.cloned(),
            request_timing: row.request_timing.cloned(),
            output_ids: row.output_ids.to_vec(),
            finish_reason: row.finish_reason.map(str::to_owned),
            prompt_tokens: row.prompt_tokens,
            completion_tokens: row.completion_tokens,
            cached_tokens: row.cached_tokens,
            reasoning_tokens: row.reasoning_tokens,
            output_token_logprobs: row.output_token_logprobs.to_vec(),
            output_token_cumulative_probs: row.output_token_cumulative_probs.to_vec(),
            finish_details: row.finish_details.cloned(),
            spec_verify_ct: row.spec_verify_ct,
            accept_draft_tokens: row.accept_draft_tokens,
            input_token_logprobs: owned(row.input_token_logprobs),
            input_top_logprobs: owned(row.input_top_logprobs),
            output_top_logprobs: owned(row.output_top_logprobs),
            output_full_vocab_topk: row.output_full_vocab_topk.to_vec(),
        }
    }
}

/// An engine's latest scheduler load, as reported with its outputs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineLoad {
    /// Running requests.
    pub num_running: i64,
    /// Waiting requests.
    pub num_waiting: i64,
    /// KV pages in use by active requests.
    pub kv_active_pages: i64,
    /// KV pages in total.
    pub kv_total_pages: i64,
    /// Resident LCM blocks, including reclaimable prefix-cache entries.
    pub kv_used_pages: i64,
    /// Prompt plus committed output tokens; absent on older engines.
    pub num_resident_tokens: Option<i64>,
    /// Pending uncached prompt work; absent on older engines.
    pub num_waiting_uncached_tokens: Option<i64>,
    /// The version and native occupancy of a participating Ready engine.
    pub ready_load: Option<ReadyLoadReport>,
    received_at: Option<Instant>,
}

type StreamItem = std::result::Result<OutputChunk, StreamError>;

struct Engine {
    info: EngineInfo,
    identity: Bytes,
    /// This client's attached request streams on the engine.
    in_flight: AtomicUsize,
    load: Mutex<EngineLoad>,
    /// When the client finished the group handshake: the baseline an engine
    /// that has not reported load yet is judged from, so a just-started group
    /// is not stale before `max_age` has passed. The client reads
    /// registrations only after every engine is ready, so this is the group's
    /// completion, not each engine's own registration; a straggler delays
    /// only everyone's baseline, never resets an earlier one.
    connected_at: Instant,
}

impl Engine {
    /// When this engine last showed it was alive: its latest load report, or
    /// the completed group handshake when it has not reported yet.
    fn last_activity(&self) -> Instant {
        lock(&self.load).received_at.unwrap_or(self.connected_at)
    }
}

impl Engine {
    fn observe_load(&self, batch: &BatchTokenIDOutSlim) {
        let mut load = lock(&self.load);
        match &batch.ready_load {
            Some(report) => {
                if !self.info.ready.takes_ready_requests()
                    || report.instance_id != self.info.ready.instance_id
                    || report.report_version == 0
                    || report.observed_at_unix_ms == 0
                    || load
                        .ready_load
                        .as_ref()
                        .is_some_and(|old| old.report_version >= report.report_version)
                {
                    return;
                }
            }
            None if self.info.ready.takes_ready_requests() => return,
            None => {}
        }
        *load = EngineLoad {
            num_running: batch.num_running,
            num_waiting: batch.num_waiting,
            kv_active_pages: batch.kv_active_pages,
            kv_total_pages: batch.kv_total_pages,
            kv_used_pages: batch.kv_used_pages,
            num_resident_tokens: batch.num_resident_tokens,
            num_waiting_uncached_tokens: batch.num_waiting_uncached_tokens,
            ready_load: batch.ready_load.clone(),
            received_at: Some(Instant::now()),
        };
    }
}

/// Ready v1 streams one token per chunk without logprobs.
const MAX_READY_OUTPUT_CHUNKS: usize = 64;

// One logical request may span two engines on this same connection. The
// submitted stage retains its own stream and load count until LandingReleased.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Submitted,
    Imported,
}

#[derive(Default)]
struct Stages {
    submitted: Option<Pending>,
    imported: Option<Pending>,
}

impl Stages {
    fn slot(&mut self, stage: Stage) -> &mut Option<Pending> {
        match stage {
            Stage::Submitted => &mut self.submitted,
            Stage::Imported => &mut self.imported,
        }
    }

    fn output_stage(&self, engine: Option<usize>) -> Stage {
        if self
            .imported
            .as_ref()
            .is_some_and(|p| Some(p.engine) == engine)
        {
            Stage::Imported
        } else {
            Stage::Submitted
        }
    }
}

type Registrations = HashMap<String, Stages>;

struct Pending {
    // The submitted handle ceases to own cancellation after the same client
    // binds the remote executor. Only a stage terminal removes that entry.
    handed_off: bool,
    cancelled: bool,
    queued: Arc<AtomicUsize>,
    claim: Option<ts_wire::ReadyClaim>,
    accepted: bool,
    generation: Option<u64>,
    delivered_sequence: i64,
    engine: usize,
    tx: mpsc::UnboundedSender<StreamItem>,
    // Explicit sends and stream drop share this admission's send ownership,
    // even after its request-map entry has been removed.
    abort_sent: Arc<tokio::sync::Mutex<bool>>,
    // Counts from the latest output, used when the client ends the stream.
    prompt_tokens: i64,
    completion_tokens: i64,
    cached_tokens: i64,
    reasoning_tokens: i64,
    spec_verify_ct: Option<i64>,
}

impl Pending {
    fn abort_chunk(&self) -> OutputChunk {
        OutputChunk {
            ready_output: self
                .generation
                .map(|request_generation| ts_wire::ReadyOutputIdentity {
                    request_generation,
                    claim: self.claim.clone(),
                }),
            output_ids: Vec::new(),
            finish_reason: Some("abort".to_owned()),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
            reasoning_tokens: self.reasoning_tokens,
            output_token_logprobs: Vec::new(),
            output_token_cumulative_probs: Vec::new(),
            finish_details: None,
            spec_verify_ct: self.spec_verify_ct,
            accept_draft_tokens: None,
            input_token_logprobs: None,
            input_top_logprobs: None,
            output_top_logprobs: None,
            request_timing: None,
            output_full_vocab_topk: Vec::new(),
        }
    }
}

impl Pending {
    fn abort_target(&self, rid: &str) -> AbortTarget {
        AbortTarget {
            engine: self.engine,
            request: self.cancellation(rid),
            sent: self.abort_sent.clone(),
        }
    }

    fn cancellation(&self, rid: &str) -> EngineRequest {
        match self.generation {
            Some(request_generation) => {
                EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
                    rid: rid.to_owned(),
                    request_generation,
                    claim: self.claim.clone(),
                }))
            }
            None => EngineRequest::Abort(vec![rid.to_owned()]),
        }
    }
}

// Each stage snapshots its route under the request lock. An explicit abort
// and a later stream drop share the send result for that exact registration.
struct AbortTarget {
    engine: usize,
    request: EngineRequest,
    sent: Arc<tokio::sync::Mutex<bool>>,
}

impl AbortTarget {
    async fn send(self, shared: &Shared) -> Result<()> {
        let mut sent = self.sent.lock().await;
        if !*sent {
            shared.send(self.engine, self.request.to_frames()).await?;
            *sent = true;
        }
        Ok(())
    }
}

/// A control operation awaiting every engine's reply.
struct ControlWaiter {
    replies: Vec<ControlOutput>,
    done: oneshot::Sender<Vec<ControlOutput>>,
}

/// A partially sent mutation has an unknown DP-wide outcome. The owned turn
/// closes further admission on send failure or cancellation, but ends before
/// waiting for ACKs so a caller may bound that wait without closing the route.
struct ControlBroadcast<'a> {
    shared: &'a Shared,
    _turn: tokio::sync::MutexGuard<'a, ()>,
    completed: bool,
}

impl ControlBroadcast<'_> {
    fn complete(mut self) {
        self.completed = true;
    }
}

impl Drop for ControlBroadcast<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.shared.close(StreamError::Transport(
                "mutating control broadcast did not reach every engine; its DP-wide outcome is unknown".to_owned(),
            ));
        }
    }
}

struct AdmissionWaiter {
    engine: usize,
    attempt_nonce: String,
    queued: Arc<AtomicUsize>,
    retirement_nonce: Option<String>,
    done: oneshot::Sender<ts_wire::AdmissionReply>,
}

struct Shared {
    engines: Vec<Engine>,
    first_engine_index: u16,
    routing: Routing,
    send_timeout: Duration,
    input: RouterSendHalf,
    requests: Mutex<Registrations>,
    admissions: Mutex<HashMap<String, AdmissionWaiter>>,
    migrations: Mutex<crate::migration::MigrationHistory>,
    retirements: crate::retirement::Registry,
    admission_sessions: Arc<crate::admission_session::Registry>,
    /// The control operation in flight per reply tag: replies carry no
    /// engine or request id, so one operation of a kind is out at a time.
    controls: Mutex<HashMap<&'static str, ControlWaiter>>,
    /// Serializes the control operations of each kind.
    control_turns: Mutex<HashMap<&'static str, Arc<tokio::sync::Mutex<()>>>>,
    /// One complete mutating broadcast at a time, never held while replies wait.
    /// Different DP engines must observe Drain and later mutations in one order.
    control_broadcast: tokio::sync::Mutex<()>,
    /// The first reason the client closed, also the flag that refuses new
    /// requests once set. A watch channel publishes it to supervisors that
    /// would otherwise learn of the close only from a failed request.
    closed_tx: watch::Sender<Option<StreamError>>,
    round_robin: AtomicUsize,
    runtime: Handle,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic while holding one of these locks leaves plain data behind.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn atomic_admission_compatible(ready: &ts_wire::EngineCoreReadyResponse) -> bool {
    ready.takes(REQUEST_TRY_ADD)
        && [
            ("TryAddReqInput", ts_wire::TryAddReqInput::FIELDS),
            ("AdmissionReply", ts_wire::AdmissionReply::FIELDS),
        ]
        .into_iter()
        .all(|(name, expected)| {
            ready.positional_layouts.get(name).is_some_and(|fields| {
                fields
                    .iter()
                    .map(String::as_str)
                    .eq(expected.iter().copied())
            })
        })
}

/// Whether the engine publishes load on its output wire: every engine that
/// serves generate requests is its replica's frontend owner, and every
/// frontend owner reports load (an encode server reports none).
fn publishes_load(info: &EngineInfo) -> bool {
    info.ready.takes(REQUEST_ADD)
}

/// Record `reason` as the client's close reason unless one is already set,
/// and return the reason the client closed with.
fn publish_close(closed: &watch::Sender<Option<StreamError>>, reason: StreamError) -> StreamError {
    // The first close wins; later closes arrived after every stream had
    // already ended. `send_if_modified` stores it atomically and even when
    // nobody is subscribed yet: `send` would drop the reason a supervisor
    // subscribing later must still see.
    closed.send_if_modified(|current| {
        if current.is_some() {
            return false;
        }
        *current = Some(reason.clone());
        true
    });
    // This call stored a reason, or an earlier close had already stored one.
    closed.borrow().clone().expect("a close was just published")
}

impl Shared {
    fn closed(&self) -> Option<StreamError> {
        self.closed_tx.borrow().clone()
    }

    /// Every engine takes requests of type `kind`.
    fn require(&self, kind: &str) -> Result<()> {
        match self
            .engines
            .iter()
            .find(|engine| !engine.info.ready.takes(kind))
        {
            Some(engine) => Err(Error::InvalidRequest(format!(
                "engine {} takes {:?} requests, not {kind:?}",
                engine.info.index, engine.info.ready.request_types
            ))),
            None => Ok(()),
        }
    }

    fn route(&self, request: &TokenizedGenerateReqInput) -> Result<usize> {
        let count = self.engines.len();
        let pinned = |rank: i64| {
            usize::try_from(rank)
                .ok()
                .filter(|rank| *rank < count)
                .ok_or_else(|| {
                    Error::InvalidRequest(format!(
                        "data_parallel_rank {rank} is outside 0..{count}"
                    ))
                })
        };
        match self.routing {
            Routing::BootstrapRoom => {
                let room = request.bootstrap_room.ok_or_else(|| {
                    Error::InvalidRequest(
                        "disaggregated serving needs a bootstrap_room on every request".to_owned(),
                    )
                })?;
                match request.data_parallel_rank {
                    Some(rank) => pinned(rank),
                    None => Ok((room % count as u64) as usize),
                }
            }
            Routing::Aggregated(policy) => {
                if let Some(rank) = request.data_parallel_rank {
                    return pinned(rank);
                }
                let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % count;
                Ok(match policy {
                    LoadBalance::RoundRobin => start,
                    // Scanning from the rotating start spreads ties.
                    LoadBalance::LeastInFlight => (0..count)
                        .map(|offset| (start + offset) % count)
                        .min_by_key(|engine| {
                            self.engines[*engine].in_flight.load(Ordering::Relaxed)
                        })
                        .expect("at least one engine"),
                    LoadBalance::MinimumCacheUsage => (0..count)
                        .map(|offset| (start + offset) % count)
                        .min_by_key(|engine| {
                            let engine = &self.engines[*engine];
                            (
                                lock(&engine.load).kv_active_pages,
                                engine.in_flight.load(Ordering::Relaxed),
                            )
                        })
                        .expect("at least one engine"),
                })
            }
        }
    }

    async fn send(&self, engine: usize, frames: Vec<Bytes>) -> Result<()> {
        let mut message = ZmqMessage::from(self.engines[engine].identity.clone());
        for frame in frames {
            message.push_back(frame);
        }
        let mut input = self.input.clone();
        match timeout(self.send_timeout, input.send(message)).await {
            Ok(sent) => Ok(sent?),
            Err(_) => Err(Error::SendTimeout {
                engine_index: self.engines[engine].info.index,
                timeout: self.send_timeout,
            }),
        }
    }

    /// Remove one stage and its routing load while holding the request lock.
    fn remove(&self, requests: &mut Registrations, rid: &str, stage: Stage) -> Option<Pending> {
        let stages = requests.get_mut(rid)?;
        let pending = stages.slot(stage).take()?;
        if stages.submitted.is_none() && stages.imported.is_none() {
            requests.remove(rid);
        }
        self.engines[pending.engine]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        Some(pending)
    }

    /// A stale stream must never unregister a later use of its request id.
    fn forget(&self, rid: &str, stage: Stage, queued: &Arc<AtomicUsize>) -> Option<Pending> {
        let mut requests = lock(&self.requests);
        let current = requests.get_mut(rid)?.slot(stage).as_ref()?;
        if current.handed_off || !Arc::ptr_eq(&current.queued, queued) {
            return None;
        }
        self.remove(&mut requests, rid, stage)
    }

    /// Cancel the execution owner and any source this client still holds.
    /// The exact claim guards a later occupancy if the caller lost the race
    /// with LandingReleased and a new admission.
    fn cancel_removed(
        self: &Arc<Self>,
        requests: &mut Registrations,
        rid: &str,
        stage: Stage,
        removed: &Pending,
    ) {
        let mut targets = vec![removed.abort_target(rid)];
        if stage == Stage::Imported {
            let source = requests
                .get_mut(rid)
                .and_then(|s| s.submitted.as_mut())
                .filter(|p| p.handed_off && p.claim == removed.claim);
            if let Some(source) = source {
                source.cancelled = true;
                targets.push(source.abort_target(rid));
            }
        }
        let shared = self.clone();
        let rid = rid.to_owned();
        self.runtime.spawn(async move {
            for target in targets {
                if let Err(error) = target.send(&shared).await {
                    warn!(rid,%error,"failed to cancel a retired request stream");
                }
            }
        });
    }

    /// The engine stamps its own index before sending over the group's shared
    /// output socket. Verify the registered incarnation before changing a stream
    /// or publishing a control notice to the adapter.
    fn ready_producer_matches(&self, notice: &ts_wire::ReadyNotice) -> bool {
        let Some(index) = notice.producer_engine_index else {
            return notice.migration.is_none();
        };
        let Some(engine) = index
            .checked_sub(self.first_engine_index)
            .and_then(|i| self.engines.get(usize::from(i)))
        else {
            return false;
        };
        let ready = &engine.info.ready;
        if !ready.takes_ready_requests() {
            return false;
        }
        let id = &ready.instance_id;
        let role_matches = match notice.kind.as_str() {
            "ClaimConfirmed" | "Failed" | "LandingReleased" => id == &notice.claim.landing_id,
            "ExecutorHello" | "RetirementEnrolled" => id == &notice.claim.executor_id,
            "Migration" => notice.migration.is_some(),
            _ => true,
        };
        role_matches
            && notice.migration.as_ref().is_none_or(|delta| {
                delta.version == 1
                    && !delta.stages.is_empty()
                    && delta.stages.len() <= 6
                    && delta
                        .stages
                        .iter()
                        .all(|stage| &stage.observer_id == id && stage.is_valid_for(&notice.claim))
            })
    }

    fn observe_ready(&self, notice: &ts_wire::ReadyNotice) {
        if notice.migration.is_some() {
            lock(&self.migrations).observe(notice);
        }
        let claim = &notice.claim;
        let mut requests = lock(&self.requests);
        if notice.kind == "Failed" {
            for stage in [Stage::Submitted, Stage::Imported] {
                let matches = requests
                    .get_mut(&claim.rid)
                    .and_then(|s| s.slot(stage).as_ref())
                    .is_some_and(|p| p.claim.as_ref() == Some(claim));
                if matches {
                    if let Some(pending) = self.remove(&mut requests, &claim.rid, stage) {
                        let _ = pending.tx.send(Err(StreamError::ReadyHandoffFailed));
                    }
                }
            }
            return;
        }
        let Some(pending) = requests
            .get_mut(&claim.rid)
            .and_then(|s| s.submitted.as_mut())
        else {
            return;
        };
        if pending.generation != Some(claim.request_generation)
            || self.engines[pending.engine].info.ready.instance_id != claim.landing_id
        {
            return;
        }
        match notice.kind.as_str() {
            "ClaimConfirmed" if pending.claim.is_none() => pending.claim = Some(claim.clone()),
            "LandingReleased"
                if claim.executor_id != claim.landing_id
                    && pending.claim.as_ref() == Some(claim) =>
            {
                self.remove(&mut requests, &claim.rid, Stage::Submitted);
            }
            _ => {}
        }
    }

    fn dispatch(
        self: &Arc<Self>,
        batch: BatchTokenIDOutSlim,
    ) -> std::result::Result<(), ts_wire::Error> {
        let output_engine_index = batch.engine_index;
        let slot = batch
            .engine_index
            .checked_sub(i64::from(self.first_engine_index))
            .and_then(|slot| usize::try_from(slot).ok())
            .filter(|slot| *slot < self.engines.len());
        match slot {
            Some(slot) => self.engines[slot].observe_load(&batch),
            None => debug!(
                engine_index = batch.engine_index,
                "output from an unknown engine index"
            ),
        }

        let mut rows = OutputChunk::from_batch(batch)?;
        // Keep discarded and unconsumed rows outside the map guard's
        // lifetime, including on unwind. Cancelled rows can own large arrays.
        let mut discarded = Vec::new();
        let mut requests = lock(&self.requests);
        for (rid, chunk) in rows.by_ref() {
            let stage = requests
                .get(&rid)
                .map_or(Stage::Submitted, |s| s.output_stage(slot));
            let Some(pending) = requests.get_mut(&rid).and_then(|s| s.slot(stage).as_mut()) else {
                // Cancelled while its output was in flight.
                debug!(rid, "output for a request that is not in flight");
                discarded.push(Ok(chunk));
                continue;
            };
            // A closed receiver means the stream is being dropped; its drop
            // forgets the request.
            let finished = chunk.finish_reason.is_some();
            if pending.handed_off
                || pending.generation
                    != chunk
                        .ready_output
                        .as_ref()
                        .map(|output| output.request_generation)
            {
                discarded.push(Ok(chunk));
                continue;
            }
            if let Some(identity) = &chunk.ready_output {
                if slot != Some(pending.engine)
                    || (pending.accepted && identity.claim != pending.claim)
                    || (!pending.accepted && (identity.claim.is_some() || !finished))
                {
                    discarded.push(Ok(chunk));
                    continue;
                }
                // The frontend owns P's first token. The D stream starts at two.
                // A terminal with no token confirms the current boundary. Before
                // binding, a failed landing can end at zero or at the P boundary.
                let sequence = chunk.completion_tokens;
                let length = chunk.output_ids.len();
                if pending.accepted
                    && length == 1
                    && sequence > 0
                    && sequence <= pending.delivered_sequence
                {
                    discarded.push(Ok(chunk));
                    continue;
                }
                let valid_sequence = if pending.accepted {
                    (length == 1 && pending.delivered_sequence.checked_add(1) == Some(sequence))
                        || (length == 0 && finished && sequence == pending.delivered_sequence)
                } else {
                    finished && length == 0 && (0..=1).contains(&sequence)
                };
                let error = if !valid_sequence {
                    Some(StreamError::ReadyOutputSequence)
                } else if pending.queued.fetch_add(1, Ordering::Relaxed) >= MAX_READY_OUTPUT_CHUNKS
                {
                    Some(StreamError::ReadyOutputBackpressure)
                } else {
                    None
                };
                if let Some(error) = error {
                    let pending = self
                        .remove(&mut requests, &rid, stage)
                        .expect("present above");
                    let _ = pending.tx.send(Err(error));
                    self.cancel_removed(&mut requests, &rid, stage, &pending);
                    discarded.push(Ok(chunk));
                    continue;
                }
                pending.delivered_sequence = sequence;
            }
            pending.prompt_tokens = chunk.prompt_tokens;
            pending.completion_tokens = chunk.completion_tokens;
            pending.cached_tokens = chunk.cached_tokens;
            pending.reasoning_tokens = chunk.reasoning_tokens;
            pending.spec_verify_ct = chunk.spec_verify_ct;
            // Observe the verified CPU row, before the consumer can close its stream.
            // This opt-in trace establishes no delivery or resource-retirement proof.
            tracing::trace!(
                target: "ts_client::native_output",
                event = "native_output_verified",
                rid = rid.as_str(),
                engine_index = output_engine_index,
                registered_engine_index = self.engines[pending.engine].info.index,
                observer_id = slot.map(|slot| self.engines[slot].info.ready.retirement_instance_id.as_str()),
                request_generation = pending.generation,
                claim = ?pending.claim,
                output_ids = ?chunk.output_ids,
                prompt_tokens = chunk.prompt_tokens,
                completion_tokens = chunk.completion_tokens,
                cached_tokens = chunk.cached_tokens,
                finish_reason = chunk.finish_reason.as_deref(),
            );
            if let Err(error) = pending.tx.send(Ok(chunk)) {
                discarded.push(error.0);
            }
            if finished {
                self.remove(&mut requests, &rid, stage);
            }
        }
        drop(requests);
        Ok(())
    }

    fn dispatch_admission(&self, reply: ts_wire::AdmissionReply) {
        let mut admissions = lock(&self.admissions);
        let waiter = admissions.get(&reply.rid).filter(|waiter| {
            self.engines[waiter.engine].info.index == reply.engine_index
                && waiter.attempt_nonce == reply.attempt_nonce
        });
        let nonce = waiter
            .and_then(|waiter| waiter.retirement_nonce.clone())
            .or_else(|| {
                self.retirements.atomic_retirement_nonce(
                    reply.engine_index,
                    &reply.rid,
                    &reply.attempt_nonce,
                )
            })
            .or_else(|| {
                self.retirements
                    .contains(reply.engine_index, &reply.rid, &reply.attempt_nonce)
                    .then(|| reply.attempt_nonce.clone())
            });
        if let Some(nonce) = nonce.as_deref() {
            let result = match reply.status.as_str() {
                "accepted" | "retirement_started" => reply
                    .native_admission_id
                    .ok_or_else(|| {
                        Error::InvalidRequest("native enrollment lacks admission identity".into())
                    })
                    .and_then(|admission| {
                        self.retirements
                            .installed(reply.engine_index, &reply.rid, nonce, admission)
                    }),
                "busy" | "rejected" if reply.native_admission_id.is_none() => {
                    self.retirements.refuse(
                        reply.engine_index,
                        &reply.rid,
                        nonce,
                        reply
                            .message
                            .clone()
                            .unwrap_or_else(|| "native admission refused".into()),
                    )
                }
                _ => Err(Error::InvalidRequest(
                    "native admission reply has an invalid resource disposition".into(),
                )),
            };
            if let Err(error) = result {
                drop(admissions);
                self.close(StreamError::Transport(error.to_string()));
                return;
            }
        }
        if nonce.is_some() || waiter.is_some() {
            let engine = self
                .engines
                .iter()
                .find(|engine| engine.info.index == reply.engine_index)
                .expect("matched native admission engine");
            debug!(event="native_admission_reply_recorded", rid = %reply.rid, engine_index = reply.engine_index,
                attempt_nonce = %reply.attempt_nonce, status = %reply.status,
                native_admission_id = ?reply.native_admission_id,
                has_native_admission_id = reply.native_admission_id.is_some(),
                native_message = reply.message.as_deref().unwrap_or(""),
                retirement_nonce = nonce.as_deref().unwrap_or(""),
                native_incarnation = %engine.info.ready.retirement_instance_id,
                "native admission reply matched and resource disposition recorded");
        }
        if waiter.is_none() {
            return;
        }
        let waiter = admissions.remove(&reply.rid).expect("matched waiter");
        let _ = waiter.done.send(reply);
    }

    fn forget_admission(&self, rid: &str, queued: &Arc<AtomicUsize>) {
        let mut admissions = lock(&self.admissions);
        if admissions
            .get(rid)
            .is_some_and(|w| Arc::ptr_eq(&w.queued, queued))
        {
            admissions.remove(rid);
        }
    }

    fn dispatch_control(&self, output: ControlOutput) {
        let mut controls = lock(&self.controls);
        let tag = output.tag();
        let Some(waiter) = controls.get_mut(tag) else {
            warn!(tag, "a control reply nobody waits for");
            return;
        };
        waiter.replies.push(output);
        if waiter.replies.len() == self.engines.len() {
            let waiter = controls.remove(tag).expect("present above");
            let _ = waiter.done.send(waiter.replies);
        }
    }

    /// End every stream and refuse new requests.
    fn close(&self, reason: StreamError) {
        // Every stream ends with the first close reason, even when a second
        // close reaches this point before the drain.
        let reason = publish_close(&self.closed_tx, reason);
        self.retirements.close(reason.clone());
        self.admission_sessions.close(reason.clone());
        // Dropping a waiter ends its operation with the reason.
        lock(&self.controls).clear();
        lock(&self.admissions).clear();
        let drained: Vec<Pending> = lock(&self.requests)
            .drain()
            .flat_map(|(_, stages)| [stages.submitted, stages.imported].into_iter().flatten())
            .collect();
        for pending in drained {
            self.engines[pending.engine]
                .in_flight
                .fetch_sub(1, Ordering::Relaxed);
            let _ = pending.tx.send(Err(reason.clone()));
        }
    }
}

/// The authoritative native result of one atomic admission attempt.
pub enum AdmissionResult {
    /// The engine owns the request and its capacity until native retirement.
    Accepted(RequestStream),
    /// No request state or transfer was created; the caller may requeue it.
    Busy,
}

/// A connection to every attention-DP rank in one engine group.
/// Dropping the client ends open streams with [`StreamError::ClientClosed`].
pub struct EngineClient {
    shared: Arc<Shared>,
    tasks: Vec<JoinHandle<()>>,
    ready_notices: tokio::sync::Mutex<mpsc::Receiver<ts_wire::ReadyNotice>>,
}

/// The client's sockets, bound and waiting for the engines.
///
/// Binding first lets a launcher bind `tcp://<host>:0`, read the port the OS
/// chose from [`ClientListener::handshake_address`], and start the engines
/// with it.
pub struct ClientListener {
    config: ClientConfig,
    bound: handshake::Bound,
}

impl ClientListener {
    /// Bind the handshake, input and output sockets.
    pub async fn bind(config: ClientConfig) -> Result<Self> {
        let bound = handshake::bind(&config).await?;
        Ok(Self { config, bound })
    }

    /// The handshake address the engines must dial, as bound.
    pub fn handshake_address(&self) -> &str {
        &self.bound.handshake_address
    }

    /// Wait until every engine has registered, within the configured
    /// handshake timeout.
    ///
    /// Must be called within a Tokio runtime; the client's background tasks
    /// run on it.
    pub async fn accept(self) -> Result<EngineClient> {
        let config = self.config;
        let connected = handshake::accept(self.bound, &config).await?;
        let (input, input_recv) = connected.input.split();
        // One instant for the whole group: the no-report baseline is the
        // handshake's completion, not each map entry's own sampling.
        let connected_at = Instant::now();
        let engines = connected
            .engines
            .into_iter()
            .map(|info| Engine {
                identity: Bytes::copy_from_slice(&ts_wire::engine_identity(info.index)),
                info,
                in_flight: AtomicUsize::new(0),
                load: Mutex::new(EngineLoad::default()),
                connected_at,
            })
            .collect();
        let (ready_tx, ready_rx) = mpsc::channel(64);
        let (closed_tx, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            engines,
            first_engine_index: config.first_engine_index,
            routing: config.routing,
            send_timeout: config.send_timeout,
            input,
            requests: Mutex::new(HashMap::new()),
            admissions: Mutex::new(HashMap::new()),
            migrations: Mutex::default(),
            retirements: crate::retirement::Registry::default(),
            admission_sessions: Arc::default(),
            controls: Mutex::new(HashMap::new()),
            control_turns: Mutex::new(HashMap::new()),
            control_broadcast: tokio::sync::Mutex::new(()),
            closed_tx,
            round_robin: AtomicUsize::new(0),
            runtime: Handle::current(),
        });
        let tasks = vec![
            tokio::spawn(receive_outputs(shared.clone(), connected.output, ready_tx)),
            tokio::spawn(drain_input(shared.clone(), input_recv)),
        ];
        Ok(EngineClient {
            shared,
            tasks,
            ready_notices: tokio::sync::Mutex::new(ready_rx),
        })
    }
}

impl EngineClient {
    /// Bind the frontend sockets and wait until every engine has registered.
    /// See [`ClientListener`] to learn the bound address before waiting.
    pub async fn connect(config: ClientConfig) -> Result<Self> {
        ClientListener::bind(config).await?.accept().await
    }

    /// The engines, in index order, with the configuration each registered.
    pub fn engines(&self) -> Vec<EngineInfo> {
        self.shared.engines.iter().map(|e| e.info.clone()).collect()
    }

    /// Each engine's latest reported load, in index order.
    pub fn loads(&self) -> Vec<EngineLoad> {
        self.shared
            .engines
            .iter()
            .map(|e| lock(&e.load).clone())
            .collect()
    }

    /// A complete set of reported loads, keyed by attention-DP rank.
    /// Missing capacity or an expired report makes the whole set unavailable.
    pub fn fresh_loads(&self, max_age: Duration) -> Vec<(i64, EngineLoad)> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok();
        self.shared
            .engines
            .iter()
            .map(|engine| {
                let load = lock(&engine.load).clone();
                let fresh_at_source = load.ready_load.as_ref().is_none_or(|report| {
                    now.is_some_and(|now| {
                        now.abs_diff(Duration::from_millis(report.observed_at_unix_ms)) < max_age
                    })
                });
                (load.kv_total_pages > 0
                    && fresh_at_source
                    && load.received_at.is_some_and(|at| at.elapsed() < max_age))
                .then_some((engine.info.ready.data_parallel_rank, load))
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }

    /// The generate-serving engines that have shown no sign of life within
    /// `max_age`, by engine index: the ones a supervisor may treat as gone.
    /// An engine that has not reported yet is judged from the completed group
    /// handshake, so a worker that just started is not named until `max_age`
    /// has passed; a rank that dies before its first report is still named
    /// then, and is absent from both this set and `fresh_loads` during the
    /// grace. This is not [`Self::fresh_loads`] inverted:
    /// that set also requires capacity and is complete or empty as a whole,
    /// and it is keyed by attention-DP rank (an engine index is
    /// `first_engine_index` plus that rank).
    ///
    /// An ordinary peer EOF leaves no event: the output socket drops that
    /// peer from its queue silently, so a rank whose process disappears may
    /// close nothing in [`Self::wait_closed`], and its silence is the only
    /// evidence. An abnormal peer read error or reset can still fail the
    /// output socket and close the client.
    ///
    /// Only ages are judged: a report's for an engine that has reported, the
    /// completed handshake's for one that has not. An idle engine reports
    /// about once a second, so a bound below that names healthy idle engines;
    /// a round publishes its report at the end and blocks for a weight load,
    /// a memory release or resume, or a forward longer than `max_age`. The
    /// client cannot see such an operation, so a caller that may run one must
    /// keep `max_age` above its worst case instead of withdrawing on the
    /// first sample; a rank blocked that way cannot be told from a dead one.
    /// A quiet subset while other engines keep reporting points at those
    /// engines, and is the case this method exists for. The whole group quiet
    /// at once is ambiguous: it is more likely a blocked group than every
    /// rank dying together, so withdraw on an all-stale set only when the
    /// caller knows it asked for no blocking operation.
    /// The result is advisory and recoverable: a later report clears an
    /// engine, and after the client closes no reports arrive, so every engine
    /// eventually becomes stale. Routing keeps selecting a stale engine
    /// until the caller acts. An encode server publishes no load and is left
    /// out, so a killed one is reported by neither this nor
    /// [`Self::wait_closed`].
    pub fn stale_engines(&self, max_age: Duration) -> Vec<u16> {
        self.shared
            .engines
            .iter()
            .filter(|engine| publishes_load(&engine.info))
            .filter(|engine| engine.last_activity().elapsed() >= max_age)
            .map(|engine| engine.info.index)
            .collect()
    }

    /// This client's attached request streams per engine, in index order.
    /// `abort` and `cancel` decrease this count when they detach a stream.
    /// Engine load reports track the engine's own requests and resources.
    pub fn in_flight(&self) -> Vec<usize> {
        self.shared
            .engines
            .iter()
            .map(|e| e.in_flight.load(Ordering::Relaxed))
            .collect()
    }

    /// Every rank declares attempt-bound atomic admission and matching layouts.
    pub fn supports_try_add(&self) -> bool {
        self.shared
            .engines
            .iter()
            .all(|engine| atomic_admission_compatible(&engine.info.ready))
    }

    /// A future that resolves when this client closes, with the reason.
    ///
    /// A client closes permanently the first time the engine group cannot
    /// serve: an engine announced its shutdown, the output socket failed, or
    /// the client was dropped. Every request submitted after that fails with
    /// [`Error::Unavailable`]. A supervisor uses this to withdraw the worker
    /// as soon as the engines are gone, instead of waiting for the engine
    /// process to exit or for a request to discover the closure.
    ///
    /// The reason is the one from the first close; later closes do not change
    /// it. A close before this call is remembered, and every waiter sees the
    /// same reason.
    ///
    /// The future owns its subscription, so it does not borrow the client: a
    /// supervisor may drop its last handle and still observe the
    /// [`StreamError::ClientClosed`] that the drop publishes.
    ///
    /// This misses a rank that disappears without announcing it; see
    /// [`Self::stale_engines`] for that case.
    pub fn wait_closed(&self) -> impl Future<Output = StreamError> + Send + 'static {
        let mut closed = self.shared.closed_tx.subscribe();
        async move {
            loop {
                // Clone out of the watch guard before awaiting: the guard is
                // not `Send`, and `changed` may yield.
                let current = closed.borrow().clone();
                if let Some(reason) = current {
                    return reason;
                }
                closed
                    .changed()
                    .await
                    .expect("the client's close sender vanished without publishing a reason");
            }
        }
    }

    /// Why this client is closed, if it is.
    ///
    /// This is the non-blocking form of [`Self::wait_closed`]: a supervisor
    /// checks it when it already has to make a shutdown decision, such as
    /// choosing how long to let the engine process exit before killing it.
    pub fn closed(&self) -> Option<StreamError> {
        self.shared.closed()
    }

    /// Submit a request and return its output stream.
    ///
    /// The request's `rid` must be a single string. Use a fresh id for every
    /// submission: the wire cannot distinguish late outputs or aborts for
    /// a reused id. Dropping the stream before its last chunk sends a
    /// best-effort abort to the engine.
    pub async fn generate(&self, request: TokenizedGenerateReqInput) -> Result<RequestStream> {
        self.submit(request, None).await.map(|(stream, _)| stream)
    }

    /// Bound the pending and unconsumed retirement receipts on this connection.
    /// Repeating the same capacity is harmless; changing it on a live client is rejected.
    pub fn enable_request_retirement(&self, capacity: usize) -> Result<()> {
        if self
            .shared
            .engines
            .iter()
            .any(|engine| !crate::retirement::compatible(&engine.info.ready))
        {
            return Err(Error::InvalidRequest(
                "every native engine must declare request_retirement_v1".into(),
            ));
        }
        self.shared.retirements.enable(capacity)?;
        self.shared.admission_sessions.enable(capacity)
    }

    /// Every native route supports the distinct closed-session protocol.
    pub fn supports_admission_seal(&self) -> bool {
        self.shared
            .engines
            .iter()
            .all(|engine| crate::admission_session::compatible(&engine.info.ready))
    }

    /// Every ordinary Add route negotiates the exact scoped session layout.
    pub fn supports_admission_session_add(&self) -> bool {
        self.shared
            .engines
            .iter()
            .all(|engine| crate::admission_session::add_compatible(&engine.info.ready))
    }

    /// Resolve a deterministic request route without advancing load-balancing state.
    /// Unpinned aggregated requests do not have a stable route before submission.
    pub fn request_engine_index(&self, request: &TokenizedGenerateReqInput) -> Result<u16> {
        if matches!(self.shared.routing, Routing::Aggregated(_))
            && request.data_parallel_rank.is_none()
        {
            return Err(Error::InvalidRequest(
                "an admission session requires a deterministic native route".into(),
            ));
        }
        Ok(self.shared.engines[self.shared.route(request)?].info.index)
    }

    /// Close only the selected native admission session, after earlier sends on that route.
    /// The caller must serialize this with its submissions and impose its retirement budget.
    pub async fn seal_request_admission(
        &self,
        engine_index: u16,
        session: ts_wire::RequestAdmissionSession,
    ) -> Result<crate::AdmissionSessionSeal> {
        let index = engine_index
            .checked_sub(self.shared.first_engine_index)
            .map(usize::from)
            .filter(|index| *index < self.shared.engines.len())
            .ok_or_else(|| Error::InvalidRequest("admission seal engine is unknown".into()))?;
        let pending = self
            .shared
            .admission_sessions
            .register(&self.shared.engines[index].info, session)?;
        self.shared
            .send(
                index,
                ts_wire::EngineRequest::SealAdmission(Box::new(pending.request.clone()))
                    .to_frames(),
            )
            .await?;
        let result = pending.wait().await?;
        if let crate::AdmissionSessionSeal::NotSubmitted(proof) = &result {
            self.shared.retirements.refuse_unsubmitted(proof)?;
        }
        Ok(result)
    }

    /// Submit on the ordinary generation path and retain a separate native retirement owner.
    /// A supplied nonce is preserved; omission creates one before the send is registered.
    pub async fn generate_with_retirement(
        &self,
        mut request: TokenizedGenerateReqInput,
    ) -> Result<(RequestStream, crate::RequestRetirement)> {
        request
            .retirement_nonce
            .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
        let (stream, retirement) = self.submit(request, None).await?;
        Ok((
            stream,
            retirement.expect("requested receipt registered before send"),
        ))
    }

    /// Preserve atomic capacity admission while registering the retirement ticket before send.
    pub async fn begin_try_generate_with_retirement(
        &self,
        mut request: TokenizedGenerateReqInput,
    ) -> Result<(PendingAdmission, crate::RequestRetirement)> {
        request
            .retirement_nonce
            .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
        let (tx, rx) = oneshot::channel();
        let (stream, retirement) = self.submit(request, Some(tx)).await?;
        Ok((
            PendingAdmission { stream, rx },
            retirement.expect("requested receipt registered before send"),
        ))
    }

    /// Take an import already enrolled by the native output notice, before accepting it.
    /// Pending and unconsumed exact registrations share one ticket; an unknown or changed
    /// claim, engine incarnation or nonce is rejected.
    pub fn observe_executor_retirement(
        &self,
        engine_index: u16,
        claim: &ts_wire::ReadyClaim,
        nonce: &str,
    ) -> Result<crate::RequestRetirement> {
        let engine = engine_index
            .checked_sub(self.shared.first_engine_index)
            .and_then(|index| self.shared.engines.get(usize::from(index)))
            .ok_or_else(|| Error::InvalidRequest("retirement executor engine is unknown".into()))?;
        self.shared
            .retirements
            .observe_executor(&engine.info, claim, nonce)
    }

    /// The next verified native certificate, independent of output-stream cancellation.
    pub async fn next_retired_notice(&self) -> Result<ts_wire::RequestRetired> {
        self.shared.retirements.next().await
    }

    /// Atomically ask the engine to accept this request and its capacity budget.
    ///
    /// Only `Busy` proves that nothing was submitted. An error or cancellation
    /// after sending has an uncertain outcome: cancel the original request and
    /// never replay it on another worker. Dropping this future sends that cancel.
    /// An engine without compatible `try_add_v2` is rejected before sending.
    pub async fn try_generate(
        &self,
        request: TokenizedGenerateReqInput,
    ) -> Result<AdmissionResult> {
        self.begin_try_generate(request).await?.accepted().await
    }

    /// Send an atomic admission attempt without waiting for its acceptance ACK.
    ///
    /// Callers may serialize this send with Drain, then release that submission
    /// lock before awaiting [`PendingAdmission::accepted`]. The returned owner
    /// preserves cancellation of the original request throughout the ACK wait.
    pub async fn begin_try_generate(
        &self,
        request: TokenizedGenerateReqInput,
    ) -> Result<PendingAdmission> {
        let (tx, rx) = oneshot::channel();
        let (stream, _) = self.submit(request, Some(tx)).await?;
        Ok(PendingAdmission { stream, rx })
    }

    async fn submit(
        &self,
        request: TokenizedGenerateReqInput,
        acknowledgement: Option<oneshot::Sender<ts_wire::AdmissionReply>>,
    ) -> Result<(RequestStream, Option<crate::RequestRetirement>)> {
        let rid = match &request.rid {
            Some(StrOrList::One(rid)) => rid.clone(),
            _ => {
                return Err(Error::InvalidRequest(
                    "a generate request needs a single string rid".to_owned(),
                ))
            }
        };
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        // A cancelled request's reply may still be in flight when its RID is
        // reused. Bind this admission independently of its Ready output identity.
        let attempt_nonce = acknowledgement
            .as_ref()
            .map(|_| uuid::Uuid::new_v4().to_string());
        let atomic = attempt_nonce.is_some();
        if atomic {
            if let Some(engine) = self
                .shared
                .engines
                .iter()
                .find(|engine| !atomic_admission_compatible(&engine.info.ready))
            {
                return Err(Error::InvalidRequest(format!(
                    "engine {} does not support attempt-bound atomic admission with compatible layouts",
                    engine.info.index
                )));
            }
        } else {
            self.shared.require(REQUEST_ADD)?;
        }
        let engine = self.shared.route(&request)?;
        if let Some(session) = &request.admission_session {
            if !crate::admission_session::add_compatible(&self.shared.engines[engine].info.ready)
                || !session.is_valid()
                || session.rid != rid
                || request.retirement_nonce.as_deref() != Some(session.retirement_nonce.as_str())
                || request
                    .ready_generation
                    .is_some_and(|generation| generation != session.request_generation)
                || request
                    .ready_deadline_unix_ms
                    .is_some_and(|deadline| deadline != session.deadline_unix_ms)
                || request.ready_generation.is_some() != request.ready_deadline_unix_ms.is_some()
            {
                return Err(Error::InvalidRequest(
                    "native ordinary Add lacks compatible admission session capability or identity"
                        .into(),
                ));
            }
        }
        if request.ready_generation.is_some()
            && !self.shared.engines[engine]
                .info
                .ready
                .takes_ready_requests()
        {
            return Err(Error::InvalidRequest(
                "the landing engine lacks Decode Ready support".into(),
            ));
        }
        debug!(rid, engine, routing = ?self.shared.routing, bootstrap_room = request.bootstrap_room, "generate request routed");
        let (tx, rx) = mpsc::unbounded_channel();
        let queued = Arc::new(AtomicUsize::new(0));
        let ready = request.ready_generation.is_some();
        let retirement_nonce = request.retirement_nonce.clone();
        let retirement_session = request.admission_session.clone().or_else(|| {
            Some(ts_wire::RequestAdmissionSession {
                rid: rid.clone(),
                request_generation: request.ready_generation?,
                retirement_nonce: retirement_nonce.clone()?,
                deadline_unix_ms: request.ready_deadline_unix_ms?,
            })
        });
        let retirement;
        {
            // Register before sending: outputs can arrive before `send`
            // returns.
            let mut requests = lock(&self.shared.requests);
            if let Some(reason) = self.shared.closed() {
                return Err(Error::Unavailable(reason));
            }
            // A terminal output can precede its admission ACK. That attempt
            // still owns its reply identity even after output routing retires.
            if requests.contains_key(&rid) || lock(&self.shared.admissions).contains_key(&rid) {
                return Err(Error::DuplicateRequestId(rid));
            }
            retirement = retirement_nonce
                .as_deref()
                .map(|nonce| {
                    self.shared.retirements.register(
                        &self.shared.engines[engine].info,
                        &rid,
                        nonce,
                        None,
                        retirement_session.as_ref(),
                    )
                })
                .transpose()?;
            if let (Some(ticket), Some(attempt)) = (&retirement, &attempt_nonce) {
                self.shared.retirements.bind_atomic(ticket, attempt)?;
            }
            requests.insert(
                rid.clone(),
                Stages {
                    submitted: Some(Pending {
                        abort_sent: Arc::new(tokio::sync::Mutex::new(false)),
                        prompt_tokens: request.input_ids.as_ref().map_or(0, Vec::len) as i64,
                        completion_tokens: 0,
                        cached_tokens: 0,
                        reasoning_tokens: 0,
                        spec_verify_ct: None,
                        engine,
                        tx,
                        generation: request.ready_generation,
                        delivered_sequence: 1,
                        queued: queued.clone(),
                        claim: None,
                        accepted: false,
                        cancelled: false,
                        handed_off: false,
                    }),
                    imported: None,
                },
            );
            self.shared.engines[engine]
                .in_flight
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(done) = acknowledgement {
            lock(&self.shared.admissions).insert(
                rid.clone(),
                AdmissionWaiter {
                    engine,
                    attempt_nonce: attempt_nonce.clone().expect("atomic acknowledgement"),
                    queued: queued.clone(),
                    retirement_nonce,
                    done,
                },
            );
        }
        let frames = if let Some(attempt_nonce) = attempt_nonce {
            EngineRequest::TryAdd(Box::new(ts_wire::TryAddReqInput {
                attempt_nonce,
                request,
            }))
        } else {
            EngineRequest::Add(Box::new(request))
        }
        .to_frames();
        // Own cancellation before the first await, including a cancelled send
        // whose delivery may already have committed at the native engine.
        let stream = RequestStream {
            stage: Stage::Submitted,
            shared: self.shared.clone(),
            rid,
            rx,
            queued,
            ready,
            done: false,
        };
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        self.shared.send(engine, frames).await?;
        Ok((stream, retirement))
    }

    /// Run a control operation on every engine and return their replies,
    /// one per engine, in arrival order. Operations of one kind run one at
    /// a time; some (a `wait` pause, a weight load) answer only when done,
    /// so callers bound the wait themselves. An engine that takes no control
    /// operations (an EPD encode server) refuses the call before it is sent:
    /// it would answer none. Once dispatched, cancellation stops only the caller
    /// waiting; the operation retains its turn until all replies arrive or the
    /// connection closes. A send failure closes the connection because a partial
    /// broadcast cannot be safely correlated with subsequent operations.
    pub async fn control(&self, request: ControlRequest) -> Result<Vec<ControlOutput>> {
        self.control_owned(request, None).await
    }

    /// Bound queueing, sends and replies by one total budget. Before dispatch,
    /// expiry leaves the connection usable. Once dispatched, expiry closes it
    /// before releasing the operation turn: late replies have no request id.
    /// The deadline belongs to the operation and survives caller cancellation.
    pub async fn control_with_timeout(
        &self,
        request: ControlRequest,
        timeout: Duration,
    ) -> Result<Vec<ControlOutput>> {
        if timeout.is_zero() {
            return Err(Error::InvalidRequest(
                "control timeout must be positive".into(),
            ));
        }
        self.control_owned(request, Some(timeout)).await
    }

    async fn control_owned(
        &self,
        request: ControlRequest,
        operation_timeout: Option<Duration>,
    ) -> Result<Vec<ControlOutput>> {
        let deadline = operation_timeout
            .map(|budget| {
                tokio::time::Instant::now()
                    .checked_add(budget)
                    .map(|deadline| (deadline, budget))
                    .ok_or_else(|| Error::InvalidRequest("control timeout is too large".into()))
            })
            .transpose()?;
        if matches!(&request, ControlRequest::Drain(_)) {
            for engine in &self.shared.engines {
                if !engine
                    .info
                    .ready
                    .positional_layouts
                    .0
                    .iter()
                    .any(|(name, fields)| {
                        name == "DrainReqInput"
                            && fields
                                .iter()
                                .map(String::as_str)
                                .eq(ts_wire::control::DrainReqInput::FIELDS.iter().copied())
                    })
                {
                    return Err(Error::InvalidRequest(format!(
                        "engine {} does not support service drain",
                        engine.info.index
                    )));
                }
            }
        }
        self.shared.require(REQUEST_CONTROL)?;
        let tag = request.reply_tag();
        let turn = lock(&self.shared.control_turns)
            .entry(tag)
            .or_default()
            .clone();
        let turn = match deadline {
            Some((deadline, budget)) => tokio::time::timeout_at(deadline, turn.lock_owned())
                .await
                .map_err(|_| Error::ControlQueueTimeout {
                    operation: tag,
                    timeout: budget,
                })?,
            None => turn.lock_owned().await,
        };
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        let shared = self.shared.clone();
        // Replies have no operation id. The dispatched operation owns the turn
        // until every reply arrives, even when the caller drops its future.
        // Keep it on the client's runtime even if a caller uses another one.
        let operation = self.shared.runtime.spawn(async move {
            let _turn = turn;
            let run = async {
                let (done, replies) = oneshot::channel();
                {
                    let mut controls = lock(&shared.controls);
                    // The client can close after the caller yields to this task.
                    // Serialize registration with close() clearing the waiters.
                    if let Some(reason) = shared.closed() {
                        return Err(Error::Unavailable(reason));
                    }
                    controls.insert(
                        tag,
                        ControlWaiter {
                            replies: Vec::new(),
                            done,
                        },
                    );
                }
                let broadcast = if request.mutates_serving_state() {
                    Some(ControlBroadcast {
                        shared: &shared,
                        _turn: shared.control_broadcast.lock().await,
                        completed: false,
                    })
                } else {
                    None
                };
                let frames = EngineRequest::Control(Box::new(request)).to_frames();
                for engine in 0..shared.engines.len() {
                    if let Err(error) = shared.send(engine, frames.clone()).await {
                        // Close on every send failure, including the first engine:
                        // a timed-out send may still deliver frames, so we cannot
                        // safely attribute late replies to another operation.
                        shared.close(StreamError::Transport(error.to_string()));
                        return Err(error);
                    }
                }
                if let Some(broadcast) = broadcast {
                    broadcast.complete();
                }
                replies.await.map_err(|_| {
                    Error::Unavailable(shared.closed().unwrap_or(StreamError::ClientClosed))
                })
            };
            match deadline {
                Some((deadline, budget)) => match tokio::time::timeout_at(deadline, run).await {
                    Ok(result) => result,
                    Err(_) => {
                        shared.close(StreamError::ControlTimeout {
                            operation: tag,
                            timeout: budget,
                        });
                        Err(Error::Unavailable(shared.closed().expect("just closed")))
                    }
                },
                None => run.await,
            }
        });
        operation.await.unwrap_or_else(|error| {
            let reason = StreamError::Transport(format!("control operation failed: {error}"));
            self.shared.close(reason.clone());
            Err(Error::Unavailable(reason))
        })
    }

    /// Close service admissions on every engine and wait for accepted work to
    /// retire. The caller supplies its shutdown deadline; an elapsed deadline
    /// does not mean DMA or output delivery has completed.
    pub async fn drain(&self) -> Result<Vec<ControlOutput>> {
        self.control(ControlRequest::Drain(ts_wire::control::DrainReqInput {
            rid: None,
            http_worker_ipc: None,
        }))
        .await
    }

    /// Send an EPD encode server an item to embed. Nothing answers: the
    /// embedding reaches the prefill ranks waiting under the request's room
    /// over the transfer engine. Requests go to the engines in turn.
    pub async fn encode(&self, request: EncodeRequest) -> Result<()> {
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        self.shared.require(REQUEST_ENCODE)?;
        let engine =
            self.shared.round_robin.fetch_add(1, Ordering::Relaxed) % self.shared.engines.len();
        let frames = EngineRequest::Encode(Box::new(request)).to_frames();
        self.shared.send(engine, frames).await
    }

    /// Pause or resume new peer pulls on every replica served by this connection.
    pub async fn set_ready_paused(&self, paused: bool) -> Result<()> {
        self.shared.require(ts_wire::frames::REQUEST_READY_PAUSE)?;
        for engine in 0..self.shared.engines.len() {
            self.shared
                .send(engine, EngineRequest::ReadyPause(paused).to_frames())
                .await?;
        }
        Ok(())
    }

    /// Read a stage notification for the external result adapter. The adapter checks
    /// the source's confirmation independently before accepting the executor.
    pub async fn next_ready_notice(&self) -> Result<ts_wire::ReadyNotice> {
        let mut status = self.shared.closed_tx.subscribe();
        let mut notices = self.ready_notices.lock().await;
        tokio::select! {
            biased;
            reason = status.wait_for(Option::is_some) => {
                let reason = reason.ok().and_then(|value| value.clone()).unwrap_or(StreamError::ClientClosed);
                Err(Error::Unavailable(reason))
            }
            notice = notices.recv() => notice.ok_or_else(|| Error::Unavailable(self.shared.closed().unwrap_or(StreamError::ClientClosed))),
        }
    }

    /// Read the most recent retained observations for this full migration claim.
    /// Give the other frontend when landing and execution use different connections.
    /// Milestones are sorted by protocol phase. Reading has no accounting side effects.
    pub fn migration_record(
        &self,
        claim: &ts_wire::ReadyClaim,
        peer: Option<&Self>,
    ) -> Result<Option<ts_wire::ReadyNotice>> {
        let local = lock(&self.shared.migrations).get(claim);
        let remote = peer.and_then(|p| lock(&p.shared.migrations).get(claim));
        match (local, remote) {
            (Some(mut record), Some(other)) => {
                crate::migration::merge(&mut record, &other)?;
                Ok(Some(record))
            }
            (record, None) | (None, record) => Ok(record),
        }
    }

    fn executor_index(&self, engine_index: u16, claim: &ts_wire::ReadyClaim) -> Result<usize> {
        self.shared
            .engines
            .iter()
            .position(|e| {
                e.info.index == engine_index
                    && e.info.ready.instance_id == claim.executor_id
                    && e.info.ready.takes_ready_requests()
            })
            .ok_or_else(|| Error::InvalidRequest("unknown Decode Ready executor".into()))
    }

    /// Cancel an exact prepared or accepted executor even before its output stream
    /// has been registered. A later reuse of the rid has a different claim.
    pub async fn cancel_executor(
        &self,
        engine_index: u16,
        claim: &ts_wire::ReadyClaim,
    ) -> Result<()> {
        let engine = self.executor_index(engine_index, claim)?;
        let cancel = EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: claim.rid.clone(),
            request_generation: claim.request_generation,
            claim: Some(claim.clone()),
        }));
        self.shared.send(engine, cancel.to_frames()).await
    }

    /// Register an imported request's output and cancellation target before sending
    /// ExecutorAccepted. A local executor continues on its original request stream.
    /// Repeating an already-bound claim re-sends the acknowledgement and
    /// returns None; its original stream remains the sole output consumer.
    pub async fn accept_executor(
        &self,
        engine_index: u16,
        claim: ts_wire::ReadyClaim,
    ) -> Result<Option<RequestStream>> {
        let engine = self.executor_index(engine_index, &claim)?;
        let rid = claim.rid.clone();
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        let stream = {
            let mut requests = lock(&self.shared.requests);
            if let Some(reason) = self.shared.closed() {
                return Err(Error::Unavailable(reason));
            }
            if let Some(pending) = requests.get(&rid).and_then(|s| s.imported.as_ref()) {
                if pending.engine != engine
                    || pending.claim.as_ref() != Some(&claim)
                    || pending.cancelled
                {
                    return Err(Error::DuplicateRequestId(rid));
                }
                // The lifetime of an imported output can exceed its landing stage.
                // Re-acknowledge the same live stream after LandingReleased, too.
                None
            } else if claim.landing_id == claim.executor_id {
                let pending = requests
                    .get_mut(&rid)
                    .and_then(|s| s.submitted.as_mut())
                    .filter(|p| {
                        !p.cancelled && p.engine == engine && p.claim.as_ref() == Some(&claim)
                    })
                    .ok_or_else(|| {
                        Error::InvalidRequest(
                            "local Ready claim is not confirmed or has ended".into(),
                        )
                    })?;
                pending.accepted = true;
                None
            } else {
                let source = requests.get_mut(&rid).and_then(|s| s.submitted.as_mut());
                let owns_landing = self
                    .shared
                    .engines
                    .iter()
                    .any(|e| e.info.ready.instance_id == claim.landing_id);
                match (owns_landing, source) {
                    (true, Some(pending))
                        if !pending.cancelled
                            && !pending.handed_off
                            && pending.claim.as_ref() == Some(&claim)
                            && self.shared.engines[pending.engine].info.ready.instance_id
                                == claim.landing_id =>
                    {
                        pending.handed_off = true
                    }
                    (true, _) => {
                        return Err(Error::InvalidRequest(
                            "Ready landing has no matching live claim".into(),
                        ))
                    }
                    (false, Some(_)) => return Err(Error::DuplicateRequestId(rid)),
                    (false, None) => {}
                }
                let stages = requests.entry(rid.clone()).or_default();
                let (tx, rx) = mpsc::unbounded_channel();
                let queued = Arc::new(AtomicUsize::new(0));
                stages.imported = Some(Pending {
                    abort_sent: Arc::new(tokio::sync::Mutex::new(false)),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                    spec_verify_ct: None,
                    engine,
                    tx,
                    generation: Some(claim.request_generation),
                    delivered_sequence: 1,
                    queued: queued.clone(),
                    claim: Some(claim.clone()),
                    accepted: true,
                    handed_off: false,
                    cancelled: false,
                });
                self.shared.engines[engine]
                    .in_flight
                    .fetch_add(1, Ordering::Relaxed);
                Some(RequestStream {
                    shared: self.shared.clone(),
                    rid,
                    rx,
                    queued,
                    ready: true,
                    done: false,
                    stage: Stage::Imported,
                })
            }
        };
        self.shared
            .send(
                engine,
                EngineRequest::ExecutorAccepted(Box::new(claim)).to_frames(),
            )
            .await?;
        Ok(stream)
    }

    /// Ask the engine to abort a request. Its stream then ends with an
    /// `"abort"` chunk. Returns `false` if the request is not in flight.
    pub async fn abort(&self, rid: &str) -> Result<bool> {
        self.end_local(rid, false).await
    }

    /// Send native cancellation while retaining the registered output to drain.
    /// This does not synthesize a terminal result. The caller retains the stream
    /// until a native terminal or an independently verified retirement proof.
    pub async fn abort_for_drain(&self, rid: &str) -> Result<bool> {
        self.abort_matching(rid, None).await
    }

    /// Cancel a request and finish its local stream with a cancellation error.
    pub async fn cancel(&self, rid: &str) -> Result<bool> {
        self.end_local(rid, true).await
    }

    async fn end_local(&self, rid: &str, cancelled: bool) -> Result<bool> {
        // Snapshot the identity and cancellation frames under one lock. A late
        // send must never look up a newer admission reusing the same rid.
        let (stage, queued, targets) = {
            let mut requests = lock(&self.shared.requests);
            let Some(stages) = requests.get_mut(rid) else {
                return Ok(false);
            };
            let (stage, pending) = if let Some(p) = &stages.imported {
                (Stage::Imported, p)
            } else if let Some(p) = &stages.submitted {
                (Stage::Submitted, p)
            } else {
                return Ok(false);
            };
            let queued = pending.queued.clone();
            let targets = [&mut stages.imported, &mut stages.submitted]
                .into_iter()
                .flatten()
                .map(|pending| {
                    pending.cancelled = true;
                    pending.abort_target(rid)
                })
                .collect::<Vec<_>>();
            (stage, queued, targets)
        };
        let mut failure = None;
        for target in targets {
            if let Err(error) = target.send(&self.shared).await {
                failure = Some(error);
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        let pending = self.shared.forget(rid, stage, &queued);
        if let Some(pending) = pending {
            let item = if cancelled {
                Err(StreamError::Cancelled)
            } else {
                Ok(pending.abort_chunk())
            };
            let _ = pending.tx.send(item);
            Ok(true)
        } else {
            Ok(!cancelled)
        }
    }

    /// Send the wire abort and keep this client's stream attached to drain
    /// output already in transit.
    ///
    /// Unlike [`abort`](Self::abort), this does not synthesize a local
    /// `"abort"` chunk or forget the request. The native engine normally retires
    /// a client abort silently: a terminal frame and final usage may never
    /// arrive. The caller must enforce a drain deadline and drop the stream
    /// at that deadline to release this client's in-flight count. A terminal
    /// frame already in transit or a connection failure can end it earlier.
    /// Stream drop releases admission immediately; its asynchronous cleanup
    /// waits for any pending abort send and retries only if that send fails
    /// or is interrupted.
    ///
    /// Returns `true` if the abort was sent and `false` if no request was in
    /// flight. A failed or interrupted send leaves the stream attached for
    /// retry. Use a fresh id for each submission.
    pub async fn abort_engine(&self, rid: &str) -> Result<bool> {
        self.abort_matching(rid, None).await
    }

    /// Cancel the source and any bound executor for this frontend attempt.
    /// A late cancellation cannot affect a newer attempt using the same rid.
    pub async fn abort_ready_attempt(&self, rid: &str, generation: u64) -> Result<bool> {
        self.abort_matching(rid, Some(generation)).await
    }

    async fn abort_matching(&self, rid: &str, generation: Option<u64>) -> Result<bool> {
        let targets = {
            let mut requests = lock(&self.shared.requests);
            let Some(stages) = requests.get_mut(rid) else {
                return Ok(false);
            };
            [&mut stages.imported, &mut stages.submitted]
                .into_iter()
                .flatten()
                .filter(|p| generation.is_none_or(|wanted| p.generation == Some(wanted)))
                .map(|p| {
                    p.cancelled = true;
                    p.abort_target(rid)
                })
                .collect::<Vec<_>>()
        };
        if targets.is_empty() {
            return Ok(false);
        }
        let mut failure = None;
        for target in targets {
            if let Err(error) = target.send(&self.shared).await {
                failure = Some(error);
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(true)
    }
}

impl Drop for EngineClient {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
        self.shared.close(StreamError::ClientClosed);
    }
}

/// An atomic request whose send completed but whose native acceptance is pending.
/// Dropping this owner or its ACK wait cancels only the original request; an
/// unknown outcome is never converted into Busy or resubmitted elsewhere.
pub struct PendingAdmission {
    stream: RequestStream,
    rx: oneshot::Receiver<ts_wire::AdmissionReply>,
}

impl PendingAdmission {
    /// Wait for the authoritative native decision without holding a send lock.
    pub async fn accepted(self) -> Result<AdmissionResult> {
        let Self { mut stream, rx } = self;
        let reply = rx.await.map_err(|_| Error::AdmissionUncertain {
            rid: stream.rid.clone(),
            reason: stream.shared.closed().map_or_else(
                || "admission reply channel closed".to_owned(),
                |reason| reason.to_string(),
            ),
        })?;
        match reply.status.as_str() {
            "accepted" => Ok(AdmissionResult::Accepted(stream)),
            "busy" | "rejected" => {
                // A definitive refusal needs no Abort and must not leave an
                // in-flight count or cancellation route behind.
                stream
                    .shared
                    .forget(&stream.rid, stream.stage, &stream.queued);
                stream.done = true;
                if reply.status == "busy" {
                    Ok(AdmissionResult::Busy)
                } else {
                    Err(Error::InvalidRequest(
                        reply
                            .message
                            .unwrap_or_else(|| "native admission rejected".into()),
                    ))
                }
            }
            other => Err(Error::AdmissionUncertain {
                rid: stream.rid.clone(),
                reason: format!("invalid native admission status {other:?}"),
            }),
        }
    }
}

/// The outputs of one request, in order.
pub struct RequestStream {
    stage: Stage,
    shared: Arc<Shared>,
    rid: String,
    rx: mpsc::UnboundedReceiver<StreamItem>,
    queued: Arc<AtomicUsize>,
    ready: bool,
    done: bool,
}

impl RequestStream {
    /// The request id.
    pub fn rid(&self) -> &str {
        &self.rid
    }

    /// The next chunk; `None` after the chunk with a finish reason or an
    /// error.
    pub async fn next(&mut self) -> Option<StreamItem> {
        if self.done {
            return None;
        }
        let item = self.rx.recv().await;
        if self.ready && matches!(&item, Some(Ok(_))) {
            self.queued.fetch_sub(1, Ordering::Relaxed);
        }
        self.done = match &item {
            Some(Ok(chunk)) => chunk.finish_reason.is_some(),
            Some(Err(_)) | None => true,
        };
        item
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        self.shared.forget_admission(&self.rid, &self.queued);
        if self.done {
            return;
        }
        let Some(pending) = self.shared.forget(&self.rid, self.stage, &self.queued) else {
            return;
        };
        self.shared.cancel_removed(
            &mut lock(&self.shared.requests),
            &self.rid,
            self.stage,
            &pending,
        );
    }
}

async fn receive_outputs(
    shared: Arc<Shared>,
    mut output: PullSocket,
    notices: mpsc::Sender<ts_wire::ReadyNotice>,
) {
    loop {
        let message = match output.recv().await {
            Ok(message) => message,
            Err(error) => {
                // An ordinary peer EOF is not reported: a PULL socket drops
                // that peer from its queue silently, so a rank that
                // disappeared may show only as silence (see
                // `EngineClient::stale_engines`). A peer read error does
                // surface here and closes the client.
                warn!(%error, "output socket failed");
                shared.close(StreamError::Transport(error.to_string()));
                return;
            }
        };
        match EngineOutput::from_frames(&message.into_vec()) {
            Ok(EngineOutput::Ready(notice)) => {
                if !shared.ready_producer_matches(&notice) {
                    debug!(
                        kind = notice.kind,
                        "ignoring Ready notice from a mismatched producer"
                    );
                    continue;
                }
                if let Some(engine) = notice
                    .producer_engine_index
                    .and_then(|index| index.checked_sub(shared.first_engine_index))
                    .and_then(|index| shared.engines.get(usize::from(index)))
                {
                    match shared.retirements.observe_ready(&engine.info, &notice) {
                        Ok(true) => {}
                        Ok(false) => continue,
                        Err(error) => {
                            shared.close(StreamError::Transport(error.to_string()));
                            return;
                        }
                    }
                }
                shared.observe_ready(&notice);
                if notices.send(*notice).await.is_err() {
                    return;
                }
            }
            Ok(EngineOutput::Retired(receipt)) => {
                if let Err(error) = shared.retirements.receive(*receipt) {
                    shared.close(StreamError::Transport(error.to_string()));
                    return;
                }
            }
            Ok(EngineOutput::AdmissionSealed(reply)) => {
                if let Err(error) = shared.admission_sessions.receive(*reply) {
                    shared.close(StreamError::Transport(error.to_string()));
                    return;
                }
            }
            Ok(EngineOutput::Admission(reply)) => shared.dispatch_admission(reply),
            Ok(EngineOutput::Batch(batch)) => {
                if let Err(error) = shared.dispatch(*batch) {
                    warn!(%error, "invalid output batch closes the client");
                    shared.close(StreamError::Protocol(error.to_string()));
                    return;
                }
            }
            Ok(EngineOutput::Control(output)) => shared.dispatch_control(*output),
            // This client sends no control calls.
            Ok(EngineOutput::ControlReply(reply)) => {
                warn!(
                    call_id = reply.call_id,
                    "dropping a reply to a call this client never made"
                )
            }
            Ok(EngineOutput::Dead) => {
                warn!("an engine shut down");
                shared.close(StreamError::EngineDead);
                return;
            }
            Err(error) => {
                warn!(%error, "invalid engine output; closing the client");
                shared.close(StreamError::Protocol(error.to_string()));
                return;
            }
        }
    }
}

/// A Ready engine signals output failure over this independent socket even
/// when the frontend's results or stage-notice consumer has stopped reading.
async fn drain_input(shared: Arc<Shared>, mut input: RouterRecvHalf) {
    loop {
        match input.recv().await {
            Ok(message) => {
                let frames = message.into_vec();
                if let [identity, frame] = frames.as_slice() {
                    if let (Some(cause), Some(engine)) = (
                        ts_wire::frames::ReadyOutputFailure::from_frame(frame),
                        shared.engines.iter().find(|engine| {
                            engine.identity == *identity && engine.info.ready.takes_ready_requests()
                        }),
                    ) {
                        shared.close(StreamError::ReadyOutputRoute {
                            engine_index: engine.info.index,
                            cause,
                        });
                        return;
                    }
                }
                warn!(
                    frames = frames.len(),
                    "unexpected message on the input socket"
                );
            }
            Err(error) => {
                debug!(%error, "input socket receive ended");
                return;
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/support/broadcast.rs"]
mod broadcast_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The reason a client publishes is its first, whatever closes later.
    #[test]
    fn the_first_close_reason_is_the_one_kept() {
        let (closed, _) = watch::channel(None);
        assert_eq!(
            publish_close(&closed, StreamError::EngineDead),
            StreamError::EngineDead
        );
        assert_eq!(
            publish_close(&closed, StreamError::ClientClosed),
            StreamError::EngineDead
        );
        assert_eq!(*closed.borrow(), Some(StreamError::EngineDead));
    }

    /// A close that drains a stream after another close already published
    /// ends it with the first close's reason, not its own: a submission that
    /// raced the earlier drain still learns the reason the client closed for.
    #[tokio::test]
    async fn a_later_close_ends_drained_streams_with_the_first_reason() {
        use ts_wire::EngineCoreReadyResponse;
        use zeromq::{RouterSocket, Socket};

        let socket = RouterSocket::new();
        let (input, _input_recv) = socket.split();
        let (closed_tx, _) = watch::channel(None);
        let shared = Shared {
            engines: vec![Engine {
                info: EngineInfo {
                    index: 7,
                    ready: EngineCoreReadyResponse::default(),
                },
                identity: Bytes::new(),
                in_flight: AtomicUsize::new(0),
                load: Mutex::new(EngineLoad::default()),
                connected_at: Instant::now(),
            }],
            first_engine_index: 7,
            routing: Routing::Aggregated(LoadBalance::RoundRobin),
            send_timeout: Duration::from_secs(5),
            input,
            admissions: Mutex::new(HashMap::new()),
            migrations: Mutex::new(crate::migration::MigrationHistory::default()),
            retirements: crate::retirement::Registry::default(),
            admission_sessions: Arc::new(crate::admission_session::Registry::default()),
            control_broadcast: tokio::sync::Mutex::new(()),
            requests: Mutex::new(HashMap::new()),
            controls: Mutex::new(HashMap::new()),
            control_turns: Mutex::new(HashMap::new()),
            closed_tx,
            round_robin: AtomicUsize::new(0),
            runtime: Handle::current(),
        };
        shared.close(StreamError::EngineDead);

        // A submission that passed its closed check before the first close
        // can land in `requests` after that close drained them.
        let (tx, mut stream) = mpsc::unbounded_channel();
        shared.engines[0].in_flight.fetch_add(1, Ordering::Relaxed);
        lock(&shared.requests).insert(
            "racing".to_owned(),
            Stages {
                submitted: Some(Pending {
                    abort_sent: Arc::new(tokio::sync::Mutex::new(false)),
                    handed_off: false,
                    cancelled: false,
                    queued: Arc::new(AtomicUsize::new(0)),
                    claim: None,
                    accepted: false,
                    generation: None,
                    delivered_sequence: 0,
                    engine: 0,
                    tx,
                    prompt_tokens: 3,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                    spec_verify_ct: None,
                }),
                imported: None,
            },
        );

        shared.close(StreamError::ClientClosed);

        let ended = stream
            .recv()
            .await
            .expect("the later close ends the stream");
        let Err(reason) = ended else {
            panic!("the stream ended with output, not a close reason");
        };
        assert_eq!(reason, StreamError::EngineDead);
        assert_eq!(shared.engines[0].in_flight.load(Ordering::Relaxed), 0);
    }
}
