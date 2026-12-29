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

//! The engine's side of the msgpack ZMQ wire: the frontend binds, the engine
//! connects, completes the handshake (see [`ts_wire::handshake`]) and then
//! receives requests and pushes outputs.
//!
//! Socket I/O runs on its own small Tokio runtime; the loop exchanges
//! messages with it through channels and never blocks on the network.
//!
//! An EPD encode server's first rank dials the same way ([`EncodeIntake`])
//! and takes encode requests only.
//!
//! A control call ([`ControlCall`]) is turned into the engine's own control
//! operation here ([`crate::calls`]) and answered here, once its operation's
//! reply comes back: the loop sees only its own operations. The loop answers
//! each kind of operation in the order it received them, so the transport
//! keeps, per kind, who asked for each one in that order.
//! Health checks join an independently timed forward check on the I/O runtime.
//! Waiting for a probe never blocks reception of ordinary business input.

use std::{
    collections::{HashMap, VecDeque},
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

use bytes::Bytes;
use tokio::{
    runtime::Runtime,
    sync::{OwnedSemaphorePermit, Semaphore},
};
use ts_wire::{
    control::{CheckHealthReqOutput, ControlReplySlim},
    decode_frames, encode_frames,
    frames::{
        EncodeInputsReleased, REQ_TYPE_CONTROL, REQ_TYPE_ENCODE, REQ_TYPE_ENCODE_TRACKED,
        REQ_TYPE_ENCODE_WITHDRAW,
    },
    handshake::{EncoderCapacity, EncoderInit, EncoderReady, STATUS_HELLO, STATUS_READY},
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineOutput,
    EngineRequest, HandshakeInitMessage, ReadyMessage,
};
use zeromq::{
    util::PeerIdentity, DealerSocket, PushSocket, Socket, SocketOptions, SocketRecv, SocketSend,
    ZmqMessage,
};

use crate::{
    calls::{self, FLUSH_RETRY_INTERVAL},
    encode::Intake,
    event_loop::{Frontend, Load},
    health::{ForwardCheck, Health},
    output::StreamedOutput,
};

/// A transport failure during the handshake.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    /// A socket operation failed.
    #[error("zmq: {0}")]
    Zmq(#[from] zeromq::ZmqError),
    /// A handshake message did not decode.
    #[error("wire: {0}")]
    Wire(#[from] ts_wire::Error),
    /// The frontend did not answer HELLO in time.
    #[error("the frontend sent no INIT within {0:?}")]
    InitTimeout(Duration),
    /// The frontend's INIT named no input or output address.
    #[error("INIT carried no input or output address")]
    NoAddresses,
    /// The I/O runtime could not start.
    #[error("starting the transport runtime: {0}")]
    Runtime(#[from] std::io::Error),
}

fn options(identity: [u8; 2]) -> SocketOptions {
    let mut options = SocketOptions::default();
    options.peer_identity(PeerIdentity::try_from(identity.to_vec()).expect("two bytes"));
    options
}

fn message(frames: Vec<Bytes>) -> ZmqMessage {
    ZmqMessage::try_from(frames).expect("a message has frames")
}

fn runtime(name: &str) -> Result<Runtime, TransportError> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name(name)
        .enable_all()
        .build()?)
}

/// Complete the handshake as engine `engine_index`, registering with
/// `ready`, and return the connected input and output sockets.
async fn dial(
    handshake_address: &str,
    engine_index: u16,
    ready: &EngineCoreReadyResponse,
    init_timeout: Duration,
    capacity: Option<EncoderCapacity>,
) -> Result<(DealerSocket, PushSocket, bool), TransportError> {
    let identity = ts_wire::engine_identity(engine_index);
    let mut handshake = DealerSocket::with_options(options(identity));
    handshake.connect(handshake_address).await?;
    let hello = ReadyMessage {
        status: Some(STATUS_HELLO.to_owned()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
        engine_count: Some(ready.data_parallel_size),
    };
    handshake.send(message(encode_frames(&hello))).await?;
    let init = tokio::time::timeout(init_timeout, handshake.recv())
        .await
        .map_err(|_| TransportError::InitTimeout(init_timeout))??
        .into_vec();
    let payload = &init[init.len() - 1..];
    let (addresses, tracked) = if capacity.is_some() {
        let init: EncoderInit = decode_frames(payload)?;
        (init.addresses, init.encode_input_window_v1)
    } else {
        (
            decode_frames::<HandshakeInitMessage>(payload)?.addresses,
            false,
        )
    };
    let status = if tracked {
        encode_frames(&EncoderReady {
            status: STATUS_READY.to_owned(),
            encode_input_window_v1: capacity,
        })
    } else {
        encode_frames(&ReadyMessage {
            status: Some(STATUS_READY.to_owned()),
            ..hello
        })
    };
    handshake.send(message(status)).await?;
    let (Some(input_address), Some(output_address)) =
        (addresses.inputs.first(), addresses.outputs.first())
    else {
        return Err(TransportError::NoAddresses);
    };

    let mut input = DealerSocket::with_options(options(identity));
    input.connect(input_address).await?;
    input.send(message(encode_frames(ready))).await?;
    let mut output = PushSocket::new();
    output.connect(output_address).await?;
    tracing::info!(
        engine_index,
        input_address,
        output_address,
        "connected to the frontend"
    );
    Ok((input, output, tracked))
}

/// A message for the output socket.
enum Outgoing {
    /// Encoded where it was made: a control reply, the shutdown sentinel.
    Frames(Vec<Bytes>),
    /// One round's outputs and the scheduler's load, encoded on the I/O
    /// runtime's thread: at a large batch, encoding them is a sizable part
    /// of a round, which the loop then does not wait for.
    Batch(Vec<StreamedOutput>, Load),
}

impl Outgoing {
    /// The message's frames, with `engine_index` naming the producer.
    fn into_frames(self, engine_index: u16) -> Vec<Bytes> {
        match self {
            Outgoing::Frames(frames) => frames,
            Outgoing::Batch(outputs, load) => {
                EngineOutput::Batch(Box::new(output_batch(outputs, engine_index, load))).to_frames()
            }
        }
    }
}

type OutgoingSender = tokio::sync::mpsc::UnboundedSender<Outgoing>;

// A reserved slot covers both a waiter and its eventual reply. Keep room
// for immediate refusals while the shared probe is still pending.
const HEALTH_CAPACITY: usize = 256;
type HealthSender = tokio::sync::mpsc::Sender<Outgoing>;

async fn intercept_health(
    request: EngineRequest,
    health: &Option<Arc<Health>>,
    outputs: &HealthSender,
    engine_index: u16,
) -> Option<EngineRequest> {
    let invalid = match &request {
        EngineRequest::Call(call) if call.method == "check_health" => !call.args.is_empty(),
        EngineRequest::Control(req) if matches!(**req, ControlRequest::CheckHealth(_)) => false,
        _ => return Some(request),
    };
    let respond = move |success| {
        let reply = match request {
            EngineRequest::Call(call) => EngineOutput::ControlReply(ControlReplySlim {
                call_id: call.call_id,
                success,
                message: invalid.then(|| "check_health takes no arguments".to_owned()),
                engine_index: i64::from(engine_index),
            }),
            EngineRequest::Control(req) => {
                let ControlRequest::CheckHealth(req) = *req else {
                    unreachable!()
                };
                EngineOutput::Control(Box::new(ControlOutput::CheckHealth(CheckHealthReqOutput {
                    rid: req.rid,
                    http_worker_ipc: req.http_worker_ipc,
                    success,
                })))
            }
            _ => unreachable!(),
        };
        Outgoing::Frames(reply.to_frames())
    };
    // Only socket backpressure can exhaust the last slots. Never block the
    // input task waiting for a device, or drop a reply needed by a control caller.
    let slot = outputs.clone().reserve_owned().await.ok()?;
    if let Some(health) = health.as_ref().filter(|_| !invalid) {
        match health.start_check(outputs.capacity() >= HEALTH_CAPACITY / 2) {
            ForwardCheck::Ready(success) => {
                slot.send(respond(success));
            }
            pending => {
                let health = health.clone();
                tokio::spawn(async move {
                    slot.send(respond(health.finish_check(pending).await));
                });
            }
        }
    } else {
        slot.send(respond(false));
    }
    None
}

struct OutputQueue {
    business: tokio::sync::mpsc::UnboundedReceiver<Outgoing>,
    health: tokio::sync::mpsc::Receiver<Outgoing>,
    last_health: bool,
}

impl OutputQueue {
    fn new() -> (OutgoingSender, HealthSender, Self) {
        let (outputs, business) = tokio::sync::mpsc::unbounded_channel();
        let (checks, health) = tokio::sync::mpsc::channel(HEALTH_CAPACITY);
        (
            outputs,
            checks,
            Self {
                business,
                health,
                last_health: false,
            },
        )
    }

    async fn recv(&mut self) -> Option<Outgoing> {
        // Alternate backlogged lanes. Neither sustained decode nor a burst
        // of check replies can monopolize the one physical socket.
        if self.last_health {
            if let Ok(item) = self.business.try_recv() {
                self.last_health = false;
                return Some(item);
            }
        }
        tokio::select! {
            biased;
            Some(item) = self.health.recv() => {
                self.last_health = true;
                Some(item)
            }
            item = self.business.recv() => {
                self.last_health = false;
                item
            }
        }
    }
}

fn spawn_output(
    runtime: &Runtime,
    mut output: PushSocket,
    engine_index: u16,
) -> (OutgoingSender, HealthSender) {
    let (outputs, checks, mut output_rx) = OutputQueue::new();
    runtime.spawn(async move {
        while let Some(outgoing) = output_rx.recv().await {
            let frames = outgoing.into_frames(engine_index);
            if let Err(error) = output.send(message(frames)).await {
                tracing::warn!(%error, "output send failed");
                return;
            }
        }
    });
    (outputs, checks)
}

/// Tell the frontend this engine is gone, so it fails what waits on it, and
/// close the sockets.
fn hang_up(outputs: &OutgoingSender, runtime: Option<Runtime>, drain: impl FnOnce(Instant)) {
    let _ = outputs.send(Outgoing::Frames(EngineOutput::Dead.to_frames()));
    if let Some(runtime) = runtime {
        // Give the sentinel time to leave even if the input reader exited.
        let deadline = Instant::now() + Duration::from_millis(100);
        drain(deadline);
        runtime.block_on(async { tokio::time::sleep_until(deadline.into()).await });
        runtime.shutdown_timeout(Duration::from_secs(1));
    }
}

/// Who asked for a control operation the loop has: the reply goes back as
/// the operation's own reply, or as a call's.
#[derive(Debug, Clone, PartialEq)]
enum Asker {
    Operation,
    Call {
        call_id: i64,
        /// A flush call's: a refusal is retried until then.
        flush_until: Option<Instant>,
        arrived: Instant,
        /// To ask again with.
        request: Box<ControlRequest>,
    },
}

/// A refused flush call, asked again at `due`.
struct Retry {
    due: Instant,
    asker: Asker,
}

/// A connected engine's request and output channels.
pub struct EngineTransport {
    engine_index: u16,
    requests: mpsc::Receiver<EngineRequest>,
    /// The input socket closed: the frontend is gone, and the socket does
    /// not reconnect.
    closed: bool,
    outputs: OutgoingSender,
    /// By reply tag, who asked for each operation the loop has of that
    /// kind, in the order it received them.
    askers: HashMap<&'static str, VecDeque<Asker>>,
    retries: Vec<Retry>,
    runtime: Option<Runtime>,
}

impl EngineTransport {
    /// Connect as engine `engine_index` to the frontend's handshake socket
    /// and register with `ready`.
    pub fn connect(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
    ) -> Result<Self, TransportError> {
        Self::connect_inner(handshake_address, engine_index, ready, init_timeout, None)
    }

    /// Connect and register as in [`Self::connect`], sharing forward-health
    /// evidence and bounded probe ownership with the control loop.
    pub fn connect_with_health(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
        health: Arc<Health>,
    ) -> Result<Self, TransportError> {
        Self::connect_inner(
            handshake_address,
            engine_index,
            ready,
            init_timeout,
            Some(health),
        )
    }

    fn connect_inner(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
        health: Option<Arc<Health>>,
    ) -> Result<Self, TransportError> {
        let runtime = runtime("ts-transport")?;
        let (mut input, output, _) = runtime.block_on(dial(
            handshake_address,
            engine_index,
            &ready,
            init_timeout,
            None,
        ))?;

        let (request_tx, requests) = mpsc::channel();
        let (outputs, health_outputs) = spawn_output(&runtime, output, engine_index);
        runtime.spawn(async move {
            loop {
                let frames = match input.recv().await {
                    Ok(message) => message.into_vec(),
                    Err(error) => {
                        tracing::warn!(%error, "input socket closed");
                        return;
                    }
                };
                match EngineRequest::from_frames(&frames) {
                    Ok(request) => {
                        let Some(request) = intercept_health(request, &health, &health_outputs, engine_index).await else {
                            continue;
                        };
                        if request_tx.send(request).is_err() {
                            return;
                        }
                    }
                    // A malformed message (a version-skewed frontend) must not
                    // stop the engine; drop it and keep receiving.
                    Err(error) => tracing::warn!(%error, frames = frames.len(), "dropping a malformed input message"),
                }
            }
        });
        Ok(Self {
            engine_index,
            requests,
            closed: false,
            outputs,
            askers: HashMap::new(),
            retries: Vec::new(),
            runtime: Some(runtime),
        })
    }

    /// Hand `request` to the loop on behalf of `asker`.
    fn deliver(&mut self, request: ControlRequest, asker: Asker, to: &mut Vec<EngineRequest>) {
        self.askers
            .entry(request.reply_tag())
            .or_default()
            .push_back(asker);
        to.push(EngineRequest::Control(Box::new(request)));
    }

    /// What the loop gets for `received`: control calls become the engine's
    /// own operations, and a call that names none is answered at once.
    fn translate(&mut self, received: Vec<EngineRequest>) -> Vec<EngineRequest> {
        let now = Instant::now();
        let mut delivered = Vec::with_capacity(received.len());
        let due: Vec<Retry>;
        (due, self.retries) = std::mem::take(&mut self.retries)
            .into_iter()
            .partition(|retry| retry.due <= now);
        for retry in due {
            let Asker::Call { request, .. } = &retry.asker else {
                unreachable!("only calls are retried");
            };
            self.deliver((**request).clone(), retry.asker, &mut delivered);
        }
        for message in received {
            match message {
                EngineRequest::Control(request) => {
                    self.deliver(*request, Asker::Operation, &mut delivered)
                }
                EngineRequest::Call(call) => match calls::translate(&call, now) {
                    Ok(translated) => {
                        let asker = Asker::Call {
                            call_id: call.call_id,
                            flush_until: translated.flush_until,
                            arrived: now,
                            request: Box::new(translated.request.clone()),
                        };
                        self.deliver(translated.request, asker, &mut delivered);
                    }
                    Err(message) => {
                        tracing::warn!(call_id = call.call_id, %message, "refusing a control call");
                        self.send_reply(call.call_id, false, Some(message));
                    }
                },
                EngineRequest::Encode(_) => tracing::warn!(
                    "dropping an encode request: this engine runs a scheduler, not an encoder"
                ),
                other => delivered.push(other),
            }
        }
        delivered
    }

    fn send_reply(&self, call_id: i64, success: bool, message: Option<String>) {
        let reply = ControlReplySlim {
            call_id,
            success,
            message,
            engine_index: i64::from(self.engine_index),
        };
        if self
            .outputs
            .send(Outgoing::Frames(
                EngineOutput::ControlReply(reply).to_frames(),
            ))
            .is_err()
        {
            tracing::warn!("output channel closed; dropping a control reply");
        }
    }

    /// The input task ended (its socket failed): note it once.
    fn input_closed(&mut self) {
        if !self.closed {
            self.closed = true;
            tracing::error!(
                engine_index = self.engine_index,
                "the frontend's input socket closed; the engine stops"
            );
        }
    }
}

/// One step's outputs as the output wire carries them.
pub fn output_batch(
    outputs: Vec<StreamedOutput>,
    engine_index: u16,
    load: Load,
) -> BatchTokenIDOutSlim {
    let n = outputs.len();
    let prefill_work = load
        .prefill_work
        .map(|projection| projection.sample(Instant::now()));
    let mut batch = BatchTokenIDOutSlim {
        rids: Some(Vec::with_capacity(n)),
        request_timing: Vec::with_capacity(n),
        output_ids: Vec::with_capacity(n),
        finished_reasons: Vec::with_capacity(n),
        prompt_tokens: Vec::with_capacity(n),
        completion_tokens: Vec::with_capacity(n),
        cached_tokens: Vec::with_capacity(n),
        reasoning_tokens: Vec::with_capacity(n),
        output_token_logprobs_val: Vec::with_capacity(n),
        output_token_logprobs_idx: Vec::with_capacity(n),
        output_token_cumulative_probs_val: Vec::with_capacity(n),
        engine_index: i64::from(engine_index),
        num_running: load.num_running,
        num_waiting: load.num_waiting,
        kv_active_pages: load.kv_active_pages,
        kv_total_pages: load.kv_total_pages,
        kv_used_pages: load.kv_used_pages,
        num_resident_tokens: Some(load.num_resident_tokens),
        num_waiting_uncached_tokens: Some(load.num_waiting_uncached_tokens),
        estimated_running_prefill_tokens: prefill_work.map(|work| work.0),
        estimated_prefill_token_rate: prefill_work.map(|work| work.1),
        finish_reason_details: Vec::with_capacity(n),
        spec_verify_ct: Vec::new(),
        accept_draft_tokens: Vec::new(),
        input_token_logprobs_val: Vec::with_capacity(n),
        input_token_logprobs_idx: Vec::with_capacity(n),
        input_top_logprobs_val: Vec::with_capacity(n),
        input_top_logprobs_idx: Vec::with_capacity(n),
        output_top_logprobs_val: Vec::with_capacity(n),
        output_top_logprobs_idx: Vec::with_capacity(n),
        output_full_vocab_topk: Vec::new(),
    };
    for output in outputs {
        batch.request_timing.push(output.request_timing);
        batch.rids.as_mut().expect("set above").push(output.rid);
        // The logprob ids are the tokens the logprobs belong to.
        let logprob_ids = if output.output_logprobs.is_empty() {
            Vec::new()
        } else {
            output.output_ids.clone()
        };
        batch.output_ids.push(output.output_ids);
        batch
            .finished_reasons
            .push(output.finish_reason.unwrap_or("").to_owned());
        batch.prompt_tokens.push(output.prompt_tokens);
        batch.completion_tokens.push(output.completion_tokens);
        batch.cached_tokens.push(output.cached_tokens);
        batch.reasoning_tokens.push(output.reasoning_tokens);
        batch.output_token_logprobs_val.push(output.output_logprobs);
        batch.output_token_logprobs_idx.push(logprob_ids);
        batch
            .output_token_cumulative_probs_val
            .push(output.output_token_cumulative_probs);
        batch.finish_reason_details.push(output.finish_details);
        if let Some((verify_ct, accepted)) = output.spec {
            batch.spec_verify_ct.push(verify_ct);
            batch.accept_draft_tokens.push(accepted);
        }
        let (input_values, input_ids, input_top) = match output.input_logprobs {
            Some(logprobs) => (logprobs.values, logprobs.ids, logprobs.top),
            None => (Vec::new(), Vec::new(), None),
        };
        batch.input_token_logprobs_val.push(input_values);
        batch.input_token_logprobs_idx.push(input_ids);
        let (top_values, top_ids) = input_top.unwrap_or_default();
        batch.input_top_logprobs_val.push(top_values);
        batch.input_top_logprobs_idx.push(top_ids);
        let (top_values, top_ids) = output.output_top_logprobs.unwrap_or_default();
        batch.output_top_logprobs_val.push(top_values);
        batch.output_top_logprobs_idx.push(top_ids);
        if !output.output_full_vocab_topk.is_empty() {
            if batch.output_full_vocab_topk.is_empty() {
                // Ordinary-only frames keep this column entirely unallocated.
                batch.output_full_vocab_topk.reserve(n);
                batch
                    .output_full_vocab_topk
                    .resize_with(batch.output_ids.len() - 1, Bytes::new);
            }
            batch
                .output_full_vocab_topk
                .push(output.output_full_vocab_topk.into());
        } else if !batch.output_full_vocab_topk.is_empty() {
            batch.output_full_vocab_topk.push(Bytes::new());
        }
    }
    // Each optional column is per request only in a frame where some
    // request has an entry.
    fn frame_column<T>(column: &mut Vec<Vec<T>>) {
        if column.iter().all(Vec::is_empty) {
            column.clear();
        }
    }
    if batch.request_timing.iter().all(Option::is_none) {
        batch.request_timing.clear();
    }
    frame_column(&mut batch.input_token_logprobs_val);
    frame_column(&mut batch.input_token_logprobs_idx);
    frame_column(&mut batch.input_top_logprobs_val);
    frame_column(&mut batch.input_top_logprobs_idx);
    frame_column(&mut batch.output_top_logprobs_val);
    frame_column(&mut batch.output_top_logprobs_idx);
    frame_column(&mut batch.output_token_cumulative_probs_val);
    batch
}

impl Frontend for EngineTransport {
    fn receive(&mut self, wait: Option<Duration>) -> Vec<EngineRequest> {
        // A retry falls due within the wait: wait no longer than that.
        let wait = match self.retries.iter().map(|retry| retry.due).min() {
            Some(due) => wait.map(|wait| wait.min(due.saturating_duration_since(Instant::now()))),
            None => wait,
        };
        // What arrived before the input closed is still delivered first.
        let first = match wait {
            Some(timeout) => match self.requests.recv_timeout(timeout) {
                Ok(request) => Some(request),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.input_closed();
                    None
                }
            },
            None => match self.requests.try_recv() {
                Ok(request) => Some(request),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.input_closed();
                    None
                }
            },
        };
        let received = first.into_iter().chain(self.requests.try_iter()).collect();
        self.translate(received)
    }

    fn closed(&self) -> bool {
        self.closed
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, load: Load) {
        if self.outputs.send(Outgoing::Batch(outputs, load)).is_err() {
            tracing::warn!("output channel closed; dropping a batch");
        }
    }

    fn reply(&mut self, mut output: ControlOutput) {
        if let ControlOutput::GetAdmission(snapshot) = &mut output {
            snapshot.dp_rank = i64::from(self.engine_index);
        }
        if let ControlOutput::GetSharedPrefixPublication(publication) = &mut output {
            publication.dp_rank = i64::from(self.engine_index);
        }
        let asker = self
            .askers
            .get_mut(output.tag())
            .and_then(VecDeque::pop_front)
            .unwrap_or(Asker::Operation);
        let Asker::Call {
            call_id,
            flush_until,
            arrived,
            ..
        } = &asker
        else {
            let frames = EngineOutput::Control(Box::new(output)).to_frames();
            if self.outputs.send(Outgoing::Frames(frames)).is_err() {
                tracing::warn!("output channel closed; dropping a control reply");
            }
            return;
        };
        let (success, message) = output.outcome();
        let now = Instant::now();
        match flush_until {
            Some(until) if !success && now < *until => {
                // Not idle yet: ask again shortly, until the call's time is up.
                self.retries.push(Retry {
                    due: now + FLUSH_RETRY_INTERVAL,
                    asker,
                });
            }
            Some(_) if !success => {
                self.send_reply(*call_id, false, Some(calls::flush_refusal(now - *arrived)))
            }
            _ => self.send_reply(*call_id, success, message),
        }
    }
}

impl Drop for EngineTransport {
    fn drop(&mut self) {
        hang_up(&self.outputs, self.runtime.take(), |_| {});
    }
}

// Limit the socket-to-loop backlog and the bytes put in one TP exchange.
// One large inline video can travel alone. Small descriptors still take a
// full unit so a burst cannot queue an unlimited number of them.
const INTAKE_UNITS: usize = 1024;
const INTAKE_UNIT_BYTES: usize = 64 << 10;

fn intake_units(frames: &[Bytes]) -> u32 {
    let bytes = frames.iter().map(Bytes::len).sum::<usize>();
    bytes.div_ceil(INTAKE_UNIT_BYTES).clamp(1, INTAKE_UNITS) as u32
}

type QueuedInput = (Vec<Bytes>, Option<OwnedSemaphorePermit>);

/// If the runtime stops while this message waits for capacity, hand it to
/// the shutdown drain too. Its pixels may already be in shared memory.
struct WaitingInput<'a> {
    frames: Vec<Bytes>,
    queue: &'a mpsc::Sender<QueuedInput>,
}

impl WaitingInput<'_> {
    async fn enqueue(mut self, capacity: std::sync::Arc<Semaphore>) -> bool {
        let permit = capacity
            .acquire_many_owned(intake_units(&self.frames))
            .await
            .expect("intake semaphore is never closed");
        let frames = std::mem::take(&mut self.frames);
        self.queue.send((frames, Some(permit))).is_ok()
    }
}

impl Drop for WaitingInput<'_> {
    fn drop(&mut self) {
        if !self.frames.is_empty() {
            let _ = self.queue.send((std::mem::take(&mut self.frames), None));
        }
    }
}

/// An EPD encode server's connection to its frontend: the first encode
/// rank's. Legacy requests carry just their payload frames for the
/// loop to decode. Tracked inputs retain their ticket envelope;
/// a control call is answered as one this server does not take, and any
/// other message is dropped.
pub struct EncodeIntake {
    engine_index: u16,
    messages: mpsc::Receiver<QueuedInput>,
    outputs: OutgoingSender,
    runtime: Option<Runtime>,
}

impl EncodeIntake {
    /// Connect as engine `engine_index` to the frontend's handshake socket
    /// and register with `ready`.
    pub fn connect(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
    ) -> Result<Self, TransportError> {
        Self::connect_with_capacity(handshake_address, engine_index, ready, init_timeout, None)
    }

    /// Offer the common input limits to frontends requesting admission.
    pub fn connect_with_capacity(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
        capacity: Option<EncoderCapacity>,
    ) -> Result<Self, TransportError> {
        let runtime = runtime("ts-encode-intake")?;
        let (mut input, output, tracked) = runtime.block_on(dial(
            handshake_address,
            engine_index,
            &ready,
            init_timeout,
            capacity,
        ))?;
        let (outputs, _) = spawn_output(&runtime, output, engine_index);
        let (incoming, messages) = mpsc::channel();
        let capacity = std::sync::Arc::new(Semaphore::new(INTAKE_UNITS));
        let replies = outputs.clone();
        runtime.spawn(async move {
            loop {
                let mut frames = match input.recv().await {
                    Ok(message) => message.into_vec(),
                    Err(error) => {
                        tracing::warn!(%error, "the encode request socket closed");
                        return;
                    }
                };
                match frames.first().map(|frame| frame.as_ref()) {
                    Some(
                        [kind @ (REQ_TYPE_ENCODE
                        | REQ_TYPE_ENCODE_TRACKED
                        | REQ_TYPE_ENCODE_WITHDRAW)],
                    ) => {
                        if *kind == REQ_TYPE_ENCODE && !tracked {
                            frames.remove(0);
                        } else if !tracked
                            || *kind == REQ_TYPE_ENCODE
                            || !frames.get(1).is_some_and(|ticket| ticket.len() == 8)
                            || (*kind == REQ_TYPE_ENCODE_WITHDRAW && frames.len() != 2)
                            || (*kind == REQ_TYPE_ENCODE_TRACKED && frames.len() < 3)
                        {
                            tracing::warn!("dropping an invalid encoder ticket");
                            continue;
                        }
                        let waiting = WaitingInput {
                            frames,
                            queue: &incoming,
                        };
                        if !waiting.enqueue(capacity.clone()).await {
                            return;
                        }
                    }
                    Some([REQ_TYPE_CONTROL]) => match EngineRequest::from_frames(&frames) {
                        Ok(EngineRequest::Call(call)) => {
                            let reply = ControlReplySlim {
                                call_id: call.call_id,
                                success: false,
                                message: Some(format!(
                                    "{}: an EPD encode server takes no control calls",
                                    call.method
                                )),
                                engine_index: i64::from(engine_index),
                            };
                            let _ = replies.send(Outgoing::Frames(
                                EngineOutput::ControlReply(reply).to_frames(),
                            ));
                        }
                        _ => tracing::warn!(
                            "dropping a control message: an encode server takes none"
                        ),
                    },
                    _ => tracing::warn!(
                        frames = frames.len(),
                        "dropping a message: an EPD encode server takes encode requests only"
                    ),
                }
            }
        });
        Ok(Self {
            engine_index,
            messages,
            outputs,
            runtime: Some(runtime),
        })
    }
}

impl Intake for EncodeIntake {
    fn shutdown(&mut self, discard: &mut dyn FnMut(Vec<Bytes>)) {
        // Release permits as we go so the reader can reach descriptors
        // behind a full queue while the frontend receives the sentinel.
        hang_up(&self.outputs, self.runtime.take(), |deadline| {
            while let Some(left) = deadline.checked_duration_since(Instant::now()) {
                let Ok((frames, _)) = self.messages.recv_timeout(left) else {
                    break;
                };
                discard(frames);
            }
        });
        // The socket reader owns the only sender. Its last WaitingInput
        // can arrive during cancellation, even after shutdown_timeout.
        for (frames, _) in &self.messages {
            discard(frames);
        }
    }

    fn inputs_released(
        &mut self,
        tickets: Vec<u64>,
    ) -> Result<(), crate::event_loop::DataPlaneError> {
        let reply = EncodeInputsReleased {
            engine_index: self.engine_index,
            tickets,
        };
        self.outputs
            .send(Outgoing::Frames(encode_frames(&reply)))
            .map_err(|_| crate::event_loop::DataPlaneError("encoder output channel closed".into()))
    }

    fn receive(&mut self, wait: Duration) -> Vec<Vec<Bytes>> {
        let first = if wait.is_zero() {
            self.messages.try_recv().ok()
        } else {
            self.messages.recv_timeout(wait).ok()
        };
        // Keep the permits until the entire batch has been selected.
        let batch: Vec<_> = first.into_iter().chain(self.messages.try_iter()).collect();
        batch.into_iter().map(|(frames, _)| frames).collect()
    }
}

impl Drop for EncodeIntake {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            hang_up(&self.outputs, Some(runtime), |_| {});
        }
    }
}

#[cfg(test)]
mod tests {
    use ts_wire::{
        control::{ControlCall, FlushCacheReqInput, FlushCacheReqOutput, ProfileReqOutput},
        Value,
    };

    use super::*;

    type Sent = tokio::sync::mpsc::UnboundedReceiver<Outgoing>;

    fn transport(engine_index: u16) -> (EngineTransport, mpsc::Sender<EngineRequest>, Sent) {
        let (request_tx, requests) = mpsc::channel();
        let (outputs, sent) = tokio::sync::mpsc::unbounded_channel();
        let transport = EngineTransport {
            engine_index,
            requests,
            closed: false,
            outputs,
            askers: HashMap::new(),
            retries: Vec::new(),
            runtime: None,
        };
        (transport, request_tx, sent)
    }

    #[test]
    fn shutdown_drains_inputs_behind_a_full_queue() {
        let (incoming, messages) = mpsc::channel();
        let (outputs, _sent) = tokio::sync::mpsc::unbounded_channel();
        let runtime = runtime("intake-stop").unwrap();
        let capacity = std::sync::Arc::new(Semaphore::new(1));
        let (ready, waiting) = mpsc::channel();
        runtime.spawn(async move {
            for id in [1u8, 2, 3] {
                let input = WaitingInput {
                    frames: vec![Bytes::from(vec![id])],
                    queue: &incoming,
                };
                ready.send(id).unwrap();
                input.enqueue(capacity.clone()).await;
            }
        });
        for id in [1, 2] {
            assert_eq!(waiting.recv_timeout(Duration::from_secs(3)).unwrap(), id);
        }
        let mut intake = EncodeIntake {
            engine_index: 0,
            messages,
            outputs,
            runtime: Some(runtime),
        };
        let mut drained = Vec::new();
        intake.shutdown(&mut |frames| drained.push(frames[0][0]));
        assert_eq!(drained, [1, 2, 3]);
    }

    #[test]
    fn encode_intake_holds_capacity_until_handoff() {
        let (incoming, messages) = mpsc::channel();
        let (outputs, _sent) = tokio::sync::mpsc::unbounded_channel();
        let mut intake = EncodeIntake {
            engine_index: 0,
            messages,
            outputs,
            runtime: None,
        };
        let capacity = std::sync::Arc::new(Semaphore::new(3));
        let header = Bytes::from_static(b"image");
        let frames = vec![header.clone(), Bytes::from(vec![0; INTAKE_UNIT_BYTES])];
        for message in [vec![header.clone()], frames.clone()] {
            let permit = capacity
                .clone()
                .try_acquire_many_owned(intake_units(&message))
                .unwrap();
            incoming.send((message, Some(permit))).unwrap();
        }
        assert!(capacity.try_acquire().is_err());
        assert_eq!(intake.receive(Duration::ZERO), [vec![header], frames]);
        assert_eq!(capacity.available_permits(), 3);

        // Many references to one frame model a large multipart video.
        let video = vec![Bytes::from(vec![0; INTAKE_UNIT_BYTES]); INTAKE_UNITS + 1];
        assert_eq!(intake_units(&video) as usize, INTAKE_UNITS);
    }

    fn call(call_id: i64, method: &str, args: Vec<Value>) -> EngineRequest {
        EngineRequest::Call(Box::new(ControlCall {
            call_id,
            method: method.to_owned(),
            args,
        }))
    }

    #[tokio::test]
    async fn reliability_health_flood_does_not_bury_business_output() {
        let (outputs, checks, mut rx) = OutputQueue::new();
        let now = Instant::now();
        let health = Arc::new(Health::new(Duration::from_secs(5), now));
        health.mark_serving(now);
        health.observe_work(now, true);
        let producer = tokio::spawn(async move {
            let health = Some(health);
            for id in 0..4096 {
                assert!(
                    intercept_health(call(id, "check_health", vec![]), &health, &checks, 2)
                        .await
                        .is_none()
                );
            }
        });
        tokio::time::timeout(Duration::from_secs(3), async {
            while rx.health.capacity() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("flood never reached output backpressure");
        outputs
            .send(Outgoing::Batch(vec![], Load::default()))
            .unwrap();
        let mut ids = Vec::new();
        let mut business = false;
        while ids.len() < 4096 || !business {
            let next = tokio::time::timeout(Duration::from_secs(2), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(next, Outgoing::Batch(..)) {
                assert!(ids.len() <= 1, "{} replies ahead of business", ids.len());
                business = true;
            } else {
                let EngineOutput::ControlReply(reply) =
                    EngineOutput::from_frames(&next.into_frames(2)).unwrap()
                else {
                    panic!("missing control reply")
                };
                assert!(reply.success, "fresh progress must survive backpressure");
                ids.push(reply.call_id);
            }
        }
        producer.await.unwrap();
        ids.sort_unstable();
        assert_eq!(ids, (0..4096).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn reliability_stalled_probe_leaves_room_for_business_and_explicit_refusals() {
        let (_outputs, checks, mut rx) = OutputQueue::new();
        let now = Instant::now();
        let health = Arc::new(Health::new(Duration::from_secs(30), now));
        health.mark_serving(now);
        let state = Some(health.clone());
        for id in 0..=128 {
            intercept_health(call(id, "check_health", vec![]), &state, &checks, 2).await;
        }
        assert!(
            intercept_health(call(199, "flush_cache", vec![]), &state, &checks, 2)
                .await
                .is_some()
        );
        let refused = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            EngineOutput::from_frames(&refused.into_frames(2)).unwrap(),
            reply(128, false, None)
        );
        let intent = health.claim_probe().expect("one shared check");
        health.note_probe_compute_finished(intent);
        health.retire_probe(intent, true);
        for _ in 0..128 {
            let answer = tokio::time::timeout(Duration::from_secs(1), rx.recv())
                .await
                .unwrap()
                .unwrap();
            let EngineOutput::ControlReply(reply) =
                EngineOutput::from_frames(&answer.into_frames(2)).unwrap()
            else {
                panic!("expected a control reply")
            };
            assert!(reply.success);
        }
    }

    fn flushed(success: bool) -> ControlOutput {
        ControlOutput::FlushCache(FlushCacheReqOutput {
            rid: None,
            http_worker_ipc: None,
            success,
        })
    }

    fn sent(sent: &mut Sent) -> Vec<EngineOutput> {
        let mut outputs = Vec::new();
        while let Ok(outgoing) = sent.try_recv() {
            outputs.push(EngineOutput::from_frames(&outgoing.into_frames(2)).unwrap());
        }
        outputs
    }

    fn reply(call_id: i64, success: bool, message: Option<&str>) -> EngineOutput {
        EngineOutput::ControlReply(ControlReplySlim {
            call_id,
            success,
            message: message.map(str::to_owned),
            engine_index: 2,
        })
    }

    #[test]
    fn a_call_runs_as_the_engines_operation_and_is_answered_under_its_id() {
        let (mut transport, requests, mut outputs) = transport(2);
        requests.send(call(7, "stop_profile", Vec::new())).unwrap();
        let [EngineRequest::Control(request)] =
            <[_; 1]>::try_from(transport.receive(None)).unwrap()
        else {
            panic!("the call reaches the loop as an operation");
        };
        assert!(matches!(*request, ControlRequest::Profile(_)));
        transport.reply(ControlOutput::Profile(ProfileReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
            message: "Stop profiling.".to_owned(),
        }));
        assert_eq!(
            sent(&mut outputs),
            [reply(7, true, Some("Stop profiling."))]
        );
    }

    #[test]
    fn a_call_the_engine_cannot_run_is_answered_at_once() {
        let (mut transport, requests, mut outputs) = transport(2);
        requests
            .send(call(9, "update_weights", Vec::new()))
            .unwrap();
        assert!(transport.receive(None).is_empty());
        let [EngineOutput::ControlReply(refusal)] = <[_; 1]>::try_from(sent(&mut outputs)).unwrap()
        else {
            panic!("one reply");
        };
        assert_eq!((refusal.call_id, refusal.success), (9, false));
        assert!(refusal.message.unwrap().contains("update_weights"));
    }

    #[test]
    fn operations_and_calls_of_one_kind_are_answered_in_order() {
        let (mut transport, requests, mut outputs) = transport(2);
        let operation = || {
            EngineRequest::Control(Box::new(ControlRequest::FlushCache(FlushCacheReqInput {
                rid: None,
                http_worker_ipc: None,
            })))
        };
        requests.send(operation()).unwrap();
        requests.send(call(3, "flush_cache", Vec::new())).unwrap();
        requests.send(operation()).unwrap();
        assert_eq!(transport.receive(None).len(), 3);
        for _ in 0..3 {
            transport.reply(flushed(true));
        }
        assert_eq!(
            sent(&mut outputs),
            [
                EngineOutput::Control(Box::new(flushed(true))),
                reply(3, true, None),
                EngineOutput::Control(Box::new(flushed(true))),
            ]
        );
    }

    #[test]
    fn a_refused_flush_call_is_asked_again_until_its_time_is_up() {
        let (mut transport, requests, mut outputs) = transport(2);
        requests.send(call(4, "flush_cache", Vec::new())).unwrap();
        assert_eq!(transport.receive(None).len(), 1);
        transport.reply(flushed(false));
        assert!(
            sent(&mut outputs).is_empty(),
            "a refusal within the time is retried"
        );
        // The wait ends when the retry falls due, not at the frontend's wait.
        let started = Instant::now();
        let [EngineRequest::Control(retry)] =
            <[_; 1]>::try_from(transport.receive(Some(Duration::from_secs(10)))).unwrap()
        else {
            panic!("the flush is asked again");
        };
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(matches!(*retry, ControlRequest::FlushCache(_)));
        transport.reply(flushed(true));
        assert_eq!(sent(&mut outputs), [reply(4, true, None)]);

        requests.send(call(5, "flush_cache", Vec::new())).unwrap();
        assert_eq!(transport.receive(None).len(), 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        let refusal = loop {
            transport.reply(flushed(false));
            if let [EngineOutput::ControlReply(refusal)] = sent(&mut outputs).as_slice() {
                break refusal.clone();
            }
            assert_eq!(transport.receive(Some(Duration::from_secs(1))).len(), 1);
            assert!(Instant::now() < deadline, "the retries end");
        };
        assert_eq!((refusal.call_id, refusal.success), (5, false));
        assert!(refusal.message.unwrap().contains("not idle"));
    }

    #[test]
    fn a_round_s_outputs_go_out_with_the_engine_index_and_load() {
        let (mut transport, _requests, mut outputs) = transport(2);
        let output = StreamedOutput {
            output_full_vocab_topk: Vec::new(),
            rid: "r0".to_owned(),
            request_timing: None,
            output_ids: vec![7, 8],
            finish_reason: None,
            prompt_tokens: 4,
            completion_tokens: 2,
            cached_tokens: 0,
            reasoning_tokens: 1,
            output_logprobs: Vec::new(),
            output_token_cumulative_probs: Vec::new(),
            finish_details: None,
            spec: None,
            input_logprobs: None,
            output_top_logprobs: None,
        };
        let load = Load {
            num_running: 1,
            num_waiting: 3,
            kv_active_pages: 5,
            kv_total_pages: 64,
            kv_used_pages: 9,
            num_resident_tokens: 5_000_000_000,
            num_waiting_uncached_tokens: 3_000_000_000,
            prefill_work: Some(crate::prefill_work::Projection::Active {
                started_at: Instant::now() - Duration::from_secs(2),
                seconds: 1.,
                token_rate: 8_000.,
            }),
        };
        transport.send(vec![output.clone()], load);
        let [EngineOutput::Batch(batch)] = <[_; 1]>::try_from(sent(&mut outputs)).unwrap() else {
            panic!("one output batch");
        };
        assert_eq!(*batch, output_batch(vec![output.clone()], 2, load));
        assert_eq!(batch.output_full_vocab_topk.capacity(), 0);
        let mut scored = output.clone();
        scored.output_full_vocab_topk = vec![1, 2, 3];
        let mixed = output_batch(vec![output.clone(), scored, output], 2, load);
        assert_eq!(mixed.output_full_vocab_topk.len(), 3);
        assert!(mixed.output_full_vocab_topk[0].is_empty());
        assert_eq!(mixed.output_full_vocab_topk[1].as_ref(), &[1, 2, 3]);
        assert!(mixed.output_full_vocab_topk[2].is_empty());
        assert_eq!(batch.reasoning_tokens, [1]);
        assert_eq!(batch.num_resident_tokens, Some(5_000_000_000));
        assert_eq!(batch.num_waiting_uncached_tokens, Some(3_000_000_000));
        assert_eq!(batch.estimated_running_prefill_tokens, Some(0.));
        assert_eq!(batch.estimated_prefill_token_rate, Some(8_000.));
        assert_eq!(
            (batch.engine_index, batch.num_waiting, batch.kv_used_pages),
            (2, 3, 9)
        );
    }

    #[test]
    fn a_closed_input_is_noticed_after_its_last_messages() {
        let (request_tx, requests) = mpsc::channel();
        let (outputs, _sent) = tokio::sync::mpsc::unbounded_channel();
        let mut transport = EngineTransport {
            engine_index: 0,
            requests,
            closed: false,
            outputs,
            askers: HashMap::new(),
            retries: Vec::new(),
            runtime: None,
        };
        let abort = EngineRequest::Abort(vec!["r0".to_owned()]);
        request_tx.send(abort.clone()).unwrap();
        // The input task ended.
        drop(request_tx);
        assert_eq!(transport.receive(Some(Duration::from_secs(10))), [abort]);
        assert!(!transport.closed());
        // A wait returns at once: nothing can arrive any more.
        let started = std::time::Instant::now();
        assert!(transport.receive(Some(Duration::from_secs(10))).is_empty());
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(transport.closed());
    }
}
