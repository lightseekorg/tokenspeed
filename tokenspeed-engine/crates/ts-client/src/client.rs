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
    time::{Duration, Instant},
};

mod admission;
use admission::Inputs;
pub use admission::{EncodeSubmission, InputError, InputReservation};

use bytes::Bytes;
use omq_tokio::{Message, Socket};
use tokio::{
    runtime::Handle,
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
    time::timeout,
};
use tracing::{debug, warn};
use ts_wire::{
    frames::{REQUEST_ADD, REQUEST_CONTROL, REQUEST_ENCODE},
    output::{FinishDetails, PromptTopLogprobs, TopLogprobs},
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EncodeRequest, EngineOutput, EngineRequest,
    RequestOutput, StrOrList, TokenizedGenerateReqInput,
};

use crate::{
    config::{ClientConfig, LoadBalance, Routing},
    error::{Error, Result, StreamError},
    handshake::{self, EngineInfo},
};

/// Outcome of handing an Add message to the engine socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddOutcome {
    /// The socket accepted the whole message.
    Sent,
    /// The socket returned an error or timed out.
    Failed,
    /// The caller dropped the pending send. Delivery is unknown.
    Cancelled,
}

/// Actual Add frame preparation and transport costs. No engine reply is awaited.
#[derive(Debug, Clone, Copy)]
pub struct AddStats {
    /// Time spent encoding the request into frames.
    pub serialization: Duration,
    /// Time in the socket send, including backpressure.
    pub send: Duration,
    /// Sum of the Add frames, excluding routing identity and ZMTP headers.
    /// On failure or cancellation this is the attempted payload.
    pub bytes: usize,
    /// Whether the send completed.
    pub outcome: AddOutcome,
}

struct AddObservation<F: FnOnce(AddStats)> {
    observe: Option<F>,
    serialization: Duration,
    bytes: usize,
    started: Instant,
    outcome: AddOutcome,
}

impl<F: FnOnce(AddStats)> Drop for AddObservation<F> {
    fn drop(&mut self) {
        if let Some(observe) = self.observe.take() {
            observe(AddStats {
                serialization: self.serialization,
                send: self.started.elapsed(),
                bytes: self.bytes,
                outcome: self.outcome,
            });
        }
    }
}

/// One step of a request's output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputChunk {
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
    received_at: Option<Instant>,
}

impl EngineLoad {
    /// Reported within `max_age`.
    fn received_within(&self, max_age: Duration) -> bool {
        self.received_at.is_some_and(|at| at.elapsed() < max_age)
    }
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

struct Pending {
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

/// A control operation awaiting every engine's reply.
struct ControlWaiter {
    replies: Vec<ControlOutput>,
    done: oneshot::Sender<Vec<ControlOutput>>,
}

struct Shared {
    inputs: Option<Inputs>,
    engines: Vec<Engine>,
    first_engine_index: u16,
    routing: Routing,
    send_timeout: Duration,
    input: Socket,
    requests: Mutex<HashMap<String, Pending>>,
    /// The control operation in flight per reply tag: replies carry no
    /// engine or request id, so one operation of a kind is out at a time.
    controls: Mutex<HashMap<&'static str, ControlWaiter>>,
    /// Serializes the control operations of each kind.
    control_turns: Mutex<HashMap<&'static str, Arc<tokio::sync::Mutex<()>>>>,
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
        self.send_observed(engine, frames, None::<(Duration, fn(AddStats))>)
            .await
    }

    async fn send_observed(
        &self,
        engine: usize,
        frames: Vec<Bytes>,
        stats: Option<(Duration, impl FnOnce(AddStats))>,
    ) -> Result<()> {
        let bytes = if stats.is_some() {
            frames.iter().map(Bytes::len).sum()
        } else {
            0
        };
        let message = Message::multipart(
            std::iter::once(self.engines[engine].identity.clone()).chain(frames),
        );
        let mut observation = stats.map(|(serialization, observe)| AddObservation {
            observe: Some(observe),
            serialization,
            bytes,
            started: Instant::now(),
            outcome: AddOutcome::Cancelled,
        });
        let result = match timeout(self.send_timeout, self.input.send(message)).await {
            Ok(sent) => sent.map_err(Error::from),
            Err(_) => Err(Error::SendTimeout {
                engine_index: self.engines[engine].info.index,
                timeout: self.send_timeout,
            }),
        };
        if let Some(observation) = &mut observation {
            observation.outcome = if result.is_ok() {
                AddOutcome::Sent
            } else {
                AddOutcome::Failed
            };
        }
        result
    }

    /// Remove only this admission. A finished stream can outlive its map
    /// entry, and must never remove a later request using the same id.
    fn forget(&self, rid: &str, tx: &mpsc::UnboundedSender<StreamItem>) -> Option<Pending> {
        let mut requests = lock(&self.requests);
        if !requests.get(rid)?.tx.same_channel(tx) {
            return None;
        }
        let pending = requests.remove(rid).expect("matched above");
        self.engines[pending.engine]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        Some(pending)
    }

    /// Send the abort and return the original sender for matching the request.
    async fn send_abort(&self, rid: &str) -> Result<Option<mpsc::UnboundedSender<StreamItem>>> {
        let (engine, tx, abort_sent) = match lock(&self.requests).get(rid) {
            Some(pending) => (
                pending.engine,
                pending.tx.clone(),
                pending.abort_sent.clone(),
            ),
            None => return Ok(None),
        };
        self.send_abort_once(engine, rid, &abort_sent).await?;
        Ok(Some(tx))
    }

    async fn send_abort_once(
        &self,
        engine: usize,
        rid: &str,
        abort_sent: &tokio::sync::Mutex<bool>,
    ) -> Result<()> {
        // The guard owns the send across socket backpressure. Failure or
        // cancellation releases it without marking success, allowing stream
        // drop to retry; success lets the waiting cleanup skip its send.
        let mut sent = abort_sent.lock().await;
        if !*sent {
            let frames = EngineRequest::Abort(vec![rid.to_owned()]).to_frames();
            self.send(engine, frames).await?;
            *sent = true;
        }
        Ok(())
    }

    fn dispatch(&self, batch: BatchTokenIDOutSlim) -> std::result::Result<(), ts_wire::Error> {
        let slot = batch
            .engine_index
            .checked_sub(i64::from(self.first_engine_index))
            .and_then(|slot| usize::try_from(slot).ok())
            .filter(|slot| *slot < self.engines.len());
        match slot {
            Some(slot) => {
                *lock(&self.engines[slot].load) = EngineLoad {
                    num_running: batch.num_running,
                    num_waiting: batch.num_waiting,
                    kv_active_pages: batch.kv_active_pages,
                    kv_total_pages: batch.kv_total_pages,
                    kv_used_pages: batch.kv_used_pages,
                    num_resident_tokens: batch.num_resident_tokens,
                    num_waiting_uncached_tokens: batch.num_waiting_uncached_tokens,
                    received_at: Some(Instant::now()),
                };
            }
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
            let Some(pending) = requests.get_mut(&rid) else {
                // Cancelled while its output was in flight.
                debug!(rid, "output for a request that is not in flight");
                discarded.push(Ok(chunk));
                continue;
            };
            // A closed receiver means the stream is being dropped; its drop
            // forgets the request.
            let finished = chunk.finish_reason.is_some();
            pending.prompt_tokens = chunk.prompt_tokens;
            pending.completion_tokens = chunk.completion_tokens;
            pending.cached_tokens = chunk.cached_tokens;
            pending.reasoning_tokens = chunk.reasoning_tokens;
            pending.spec_verify_ct = chunk.spec_verify_ct;
            if let Err(error) = pending.tx.send(Ok(chunk)) {
                discarded.push(error.0);
            }
            if finished {
                let pending = requests.remove(&rid).expect("present above");
                self.engines[pending.engine]
                    .in_flight
                    .fetch_sub(1, Ordering::Relaxed);
            }
        }
        drop(requests);
        Ok(())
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
        // Dropping a waiter ends its operation with the reason.
        lock(&self.controls).clear();
        let drained: Vec<Pending> = lock(&self.requests).drain().map(|(_, p)| p).collect();
        for pending in drained {
            self.engines[pending.engine]
                .in_flight
                .fetch_sub(1, Ordering::Relaxed);
            let _ = pending.tx.send(Err(reason.clone()));
        }
    }
}

/// A connection to one engine group: every attention-DP rank's engine.
///
/// Dropping the client closes it with [`StreamError::ClientClosed`], unless
/// it closed earlier.
pub struct EngineClient {
    shared: Arc<Shared>,
    tasks: Vec<JoinHandle<()>>,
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
        self.accept_with_window(None).await
    }

    /// Connect one encoder. Withdraw an overdue input after `release_timeout`
    /// and close the connection if no receipt arrives within the same
    /// interval after sending the withdrawal.
    pub async fn accept_encoder(self, release_timeout: Duration) -> Result<EngineClient> {
        if self.config.num_engines != 1 || release_timeout.is_zero() {
            return Err(Error::InvalidRequest(
                "expected one encoder and a positive release timeout".into(),
            ));
        }
        self.accept_with_window(Some(release_timeout)).await
    }

    async fn accept_with_window(self, release_timeout: Option<Duration>) -> Result<EngineClient> {
        let config = self.config;
        let connected = handshake::accept(self.bound, &config, release_timeout.is_some()).await?;
        let inputs = if release_timeout.is_some() {
            let ready = &connected.engines[0].ready;
            let limit = connected
                .encoder_capacity
                .filter(|limit| ready.takes(REQUEST_ENCODE) && limit.items > 0 && limit.bytes > 0)
                .ok_or_else(|| {
                    Error::Handshake("encoder does not advertise encode_input_window_v1".into())
                })?;
            Some(Inputs::new(limit))
        } else {
            None
        };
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
        let (closed_tx, _) = watch::channel(None);
        let shared = Arc::new(Shared {
            inputs,
            engines,
            first_engine_index: config.first_engine_index,
            routing: config.routing,
            send_timeout: config.send_timeout,
            input: connected.input.clone(),
            requests: Mutex::new(HashMap::new()),
            controls: Mutex::new(HashMap::new()),
            control_turns: Mutex::new(HashMap::new()),
            closed_tx,
            round_robin: AtomicUsize::new(0),
            runtime: Handle::current(),
        });
        let mut tasks = vec![
            tokio::spawn(receive_outputs(
                shared.clone(),
                connected.output,
                connected.output_connections,
            )),
            tokio::spawn(drain_input(connected.input)),
        ];
        if let Some(limit) = release_timeout {
            tasks.push(tokio::spawn(admission::watch_inputs(shared.clone(), limit)));
        }
        Ok(EngineClient { shared, tasks })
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
        self.shared.engines.iter().map(|e| *lock(&e.load)).collect()
    }

    /// A complete set of reported loads, keyed by attention-DP rank.
    /// Missing capacity or an expired report makes the whole set unavailable.
    pub fn fresh_loads(&self, max_age: Duration) -> Vec<(i64, EngineLoad)> {
        self.shared
            .engines
            .iter()
            .map(|engine| {
                let load = *lock(&engine.load);
                (load.kv_total_pages > 0 && load.received_within(max_age))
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
    /// A rank whose process exits closes its output connection, and that
    /// closes the client (see [`Self::wait_closed`]). A rank that stops
    /// without closing its connection, such as a hung process or an
    /// unreachable host, leaves its silence as the only evidence.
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
    /// out, so a hung one is reported by neither this nor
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

    /// A future that resolves when this client closes, with the reason.
    ///
    /// A client closes permanently the first time the engine group cannot
    /// serve: an engine announced its shutdown, an engine's output
    /// connection closed, the output socket failed, or the client was
    /// dropped. Every request submitted after that fails with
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
    /// This misses a rank that stops without closing its connection; see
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
        self.generate_inner(request, None::<fn(AddStats)>).await
    }

    /// Submit as in [`Self::generate`], observing one sample per attempted socket
    /// send, including a dropped future. Validation failures produce no sample.
    /// The callback must be nonblocking and must not panic.
    pub async fn generate_observed(
        &self,
        request: TokenizedGenerateReqInput,
        observe: impl FnOnce(AddStats),
    ) -> Result<RequestStream> {
        self.generate_inner(request, Some(observe)).await
    }

    async fn generate_inner(
        &self,
        request: TokenizedGenerateReqInput,
        observe: Option<impl FnOnce(AddStats)>,
    ) -> Result<RequestStream> {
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
        self.shared.require(REQUEST_ADD)?;
        let engine = self.shared.route(&request)?;
        debug!(rid, engine, routing = ?self.shared.routing, bootstrap_room = request.bootstrap_room, "generate request routed");
        let (tx, rx) = mpsc::unbounded_channel();
        let stream = RequestStream {
            shared: self.shared.clone(),
            rid: rid.clone(),
            tx: tx.downgrade(),
            rx,
            done: false,
        };
        let pending = Pending {
            engine,
            tx,
            abort_sent: Arc::new(tokio::sync::Mutex::new(false)),
            prompt_tokens: request.input_ids.as_ref().map_or(0, Vec::len) as i64,
            completion_tokens: 0,
            cached_tokens: 0,
            reasoning_tokens: 0,
            spec_verify_ct: None,
        };
        {
            // Register before sending: outputs can arrive before `send`
            // returns.
            let mut requests = lock(&self.shared.requests);
            if let Some(reason) = self.shared.closed() {
                return Err(Error::Unavailable(reason));
            }
            if requests.contains_key(&rid) {
                return Err(Error::DuplicateRequestId(rid));
            }
            requests.insert(rid.clone(), pending);
            self.shared.engines[engine]
                .in_flight
                .fetch_add(1, Ordering::Relaxed);
        }
        let add = EngineRequest::Add(Box::new(request));
        let started = observe.as_ref().map(|_| Instant::now());
        let frames = add.to_frames();
        let serialization = started.map(|start| start.elapsed());
        drop(add);
        // The stream owns the registration across this await, including a
        // failed send or a caller dropping the submission future.
        self.shared
            .send_observed(engine, frames, serialization.zip(observe))
            .await?;
        Ok(stream)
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

    /// Send an EPD encode server an item to embed. Nothing answers: the
    /// embedding reaches the prefill ranks waiting under the request's room
    /// over the transfer engine. Requests go to the engines in turn.
    pub async fn encode(&self, request: EncodeRequest) -> Result<()> {
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason));
        }
        if self.shared.inputs.is_some() {
            return Err(Error::InvalidRequest(
                "reserve inputs before bounded encode".into(),
            ));
        }
        self.shared.require(REQUEST_ENCODE)?;
        let engine =
            self.shared.round_robin.fetch_add(1, Ordering::Relaxed) % self.shared.engines.len();
        let frames = EngineRequest::Encode(Box::new(request)).to_frames();
        self.shared.send(engine, frames).await
    }

    /// Send the wire abort and end the local stream with an `"abort"` chunk
    /// after any queued outputs. The chunk carries the latest reported token
    /// counts and verify rounds. Before the first output, it uses the submitted
    /// prompt length.
    ///
    /// Returns `true` if the abort was sent and `false` if no request was in
    /// flight. A concurrent terminal result takes precedence if it arrives
    /// before local detachment. A failed or interrupted send leaves any still
    /// active stream attached for retry. Use a fresh id for each submission.
    pub async fn abort(&self, rid: &str) -> Result<bool> {
        let Some(tx) = self.shared.send_abort(rid).await? else {
            return Ok(false);
        };
        if let Some(pending) = self.shared.forget(rid, &tx) {
            let _ = pending.tx.send(Ok(pending.abort_chunk()));
        }
        Ok(true)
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
        Ok(self.shared.send_abort(rid).await?.is_some())
    }

    /// Send an ordinary abort and end this client's stream with
    /// [`StreamError::Cancelled`], after any outputs already queued.
    /// Returns `true` only if this call closed the stream; `false` if no
    /// request was in flight or a finish, error or another cancel won.
    ///
    /// A failed send or a dropped cancel future leaves the stream attached
    /// (unless it ended independently), so cancellation can be retried.
    /// The engine may already have received the abort in either case.
    /// Success is local closure, not an engine/cache/transfer retirement
    /// fence. Use a fresh request id for any subsequent submission.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Zmq`] for an abort-send socket failure or
    /// [`Error::SendTimeout`] when sending exceeds the configured deadline.
    /// The stream remains attached for retry unless it ended independently.
    pub async fn cancel(&self, rid: &str) -> Result<bool> {
        let Some(tx) = self.shared.send_abort(rid).await? else {
            return Ok(false);
        };
        let Some(pending) = self.shared.forget(rid, &tx) else {
            return Ok(false);
        };
        let _ = pending.tx.send(Err(StreamError::Cancelled));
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

/// The outputs of one request, in order.
pub struct RequestStream {
    shared: Arc<Shared>,
    rid: String,
    /// Admission identity without keeping the output channel open.
    tx: mpsc::WeakUnboundedSender<StreamItem>,
    rx: mpsc::UnboundedReceiver<StreamItem>,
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
        self.done = match &item {
            Some(Ok(chunk)) => chunk.finish_reason.is_some(),
            Some(Err(_)) | None => true,
        };
        item
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let Some(tx) = self.tx.upgrade() else {
            return;
        };
        let Some(pending) = self.shared.forget(&self.rid, &tx) else {
            return;
        };
        let shared = self.shared.clone();
        let rid = self.rid.clone();
        self.shared.runtime.spawn(async move {
            if let Err(error) = shared
                .send_abort_once(pending.engine, &rid, &pending.abort_sent)
                .await
            {
                warn!(rid, %error, "failed to abort a dropped request");
            }
        });
    }
}

/// Outputs read per engine once an engine's connection closed, before every
/// stream ends. What the engine sent before it closed is queued by then, and
/// the socket queues at most its receive high-water mark per engine.
const OUTPUTS_AFTER_CLOSE: usize = 1024;

async fn receive_outputs(shared: Arc<Shared>, output: Socket, connections: Vec<u64>) {
    // One future for the whole loop: a new one per message would ask the
    // socket again each time and, under load, never get to its answer.
    let mut engine_closed = std::pin::pin!(engine_closed(output.clone(), connections));
    loop {
        let message = tokio::select! {
            biased;
            // First: engines that keep sending must not hide a lost one.
            () = &mut engine_closed => {
                // An engine that shut down sent its notice before closing;
                // one that was killed closes without it.
                for _ in 0..OUTPUTS_AFTER_CLOSE * shared.engines.len() {
                    let Ok(message) = output.try_recv() else {
                        break;
                    };
                    if !deliver(&shared, &message) {
                        return;
                    }
                }
                warn!("an engine's output connection closed");
                shared.close(StreamError::Transport(
                    "an engine's output connection closed".to_owned(),
                ));
                return;
            }
            received = output.recv() => match received {
                Ok(message) => message,
                Err(error) => {
                    warn!(%error, "output socket failed");
                    shared.close(StreamError::Transport(error.to_string()));
                    return;
                }
            },
        };
        if !deliver(&shared, &message) {
            return;
        }
    }
}

/// Hand an output message to its streams or control waiter; `false` once
/// the client closed: an engine announced its shutdown or sent output this
/// client cannot accept.
fn deliver(shared: &Shared, message: &Message) -> bool {
    let frames: Vec<Bytes> = message.iter().collect();
    if let Some(inputs) = &shared.inputs {
        if let Ok(ack) = ts_wire::decode_frames::<ts_wire::frames::EncodeInputsReleased>(&frames) {
            inputs.release(ack, shared.first_engine_index);
            return true;
        }
    }
    match EngineOutput::from_frames(&frames) {
        Ok(EngineOutput::Batch(batch)) => {
            if let Err(error) = shared.dispatch(*batch) {
                warn!(%error, "invalid output batch closes the client");
                shared.close(StreamError::Protocol(error.to_string()));
                return false;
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
            return false;
        }
        Err(error) => {
            warn!(%error, "invalid engine output; closing the client");
            shared.close(StreamError::Protocol(error.to_string()));
            return false;
        }
    }
    true
}

/// Wait until one of `connections` is gone. The socket keeps a connection
/// that ended until every message from it is queued.
async fn engine_closed(output: Socket, connections: Vec<u64>) {
    loop {
        let seen = output.connections_generation();
        let Ok(current) = output.connections().await else {
            break;
        };
        let listed = |id: &u64| current.iter().any(|now| now.connection_id == *id);
        if !connections.iter().all(listed) {
            return;
        }
        if output.connections_changed(seen).await.is_err() {
            break;
        }
    }
    // The socket closed; its receive fails next.
    std::future::pending().await
}

/// Engines send nothing on the input socket after registering. Receiving
/// drops what arrives anyway instead of letting it queue.
async fn drain_input(input: Socket) {
    loop {
        match input.recv().await {
            Ok(message) => warn!(
                frames = message.len(),
                "unexpected message on the input socket"
            ),
            Err(error) => {
                debug!(%error, "input socket receive ended");
                return;
            }
        }
    }
}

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

    pub(super) fn shared(inputs: Option<Inputs>) -> Shared {
        use omq_tokio::{Options, SocketType};
        use ts_wire::EngineCoreReadyResponse;

        let input = Socket::new(SocketType::Router, Options::default());
        let (closed_tx, _) = watch::channel(None);
        Shared {
            inputs,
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
            requests: Mutex::new(HashMap::new()),
            controls: Mutex::new(HashMap::new()),
            control_turns: Mutex::new(HashMap::new()),
            closed_tx,
            round_robin: AtomicUsize::new(0),
            runtime: Handle::current(),
        }
    }

    /// An engine that is lost ends the client even while the others keep the
    /// output socket full.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_lost_engine_is_noticed_while_others_keep_sending() {
        use omq_tokio::{Options, SocketType};

        let output = Socket::new(SocketType::Pull, Options::default());
        let address = output.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
        let push = || async {
            let push = Socket::new(SocketType::Push, Options::default());
            push.connect(address.as_str()).await.unwrap();
            push.wait_connected(1, Duration::from_secs(5))
                .await
                .unwrap();
            push
        };
        let lost = push().await;
        let reply = ts_wire::control::ControlReplySlim {
            call_id: 1,
            success: true,
            message: None,
            engine_index: 7,
        };
        let frames = EngineOutput::ControlReply(reply).to_frames();
        let mut busy = Vec::new();
        for _ in 0..2 {
            let (push, frames) = (push().await, frames.clone());
            busy.push(tokio::spawn(async move {
                while push.send(Message::multipart(frames.clone())).await.is_ok() {}
            }));
        }
        let shared = Arc::new(shared(None));
        let mut closed = shared.closed_tx.subscribe();
        let connections = output.connections().await.unwrap();
        let connections = connections.iter().map(|now| now.connection_id).collect();
        let receiver = tokio::spawn(receive_outputs(shared, output, connections));
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(lost);
        let noticed =
            tokio::time::timeout(Duration::from_secs(5), closed.wait_for(Option::is_some)).await;
        for task in busy {
            task.abort();
        }
        assert!(noticed.is_ok(), "a busy output socket hid a lost engine");
        receiver.await.unwrap();
    }

    /// A close that drains a stream after another close already published
    /// ends it with the first close's reason, not its own: a submission that
    /// raced the earlier drain still learns the reason the client closed for.
    #[tokio::test]
    async fn a_later_close_ends_drained_streams_with_the_first_reason() {
        let shared = shared(None);
        shared.close(StreamError::EngineDead);

        // A submission that passed its closed check before the first close
        // can land in `requests` after that close drained them.
        let (tx, mut stream) = mpsc::unbounded_channel();
        shared.engines[0].in_flight.fetch_add(1, Ordering::Relaxed);
        lock(&shared.requests).insert(
            "racing".to_owned(),
            Pending {
                engine: 0,
                tx,
                abort_sent: Arc::new(tokio::sync::Mutex::new(false)),
                prompt_tokens: 3,
                completion_tokens: 0,
                cached_tokens: 0,
                reasoning_tokens: 0,
                spec_verify_ct: None,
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
