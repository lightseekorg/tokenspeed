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

use std::{
    collections::{HashMap, VecDeque},
    sync::mpsc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use tokio::{
    runtime::Runtime,
    sync::{mpsc as async_mpsc, oneshot, watch},
};
use ts_wire::{
    control::ControlReplySlim,
    decode_frames, encode_frames,
    frames::{ReadyOutputFailure, REQ_TYPE_CONTROL, REQ_TYPE_ENCODE},
    handshake::{STATUS_HELLO, STATUS_READY},
    output::ReadyLoadReport,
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
    /// Ready requires a bounded output queue supported by the channel.
    #[error("invalid Decode Ready output queue limit or registration capability")]
    ReadyOutputLimit,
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
) -> Result<(DealerSocket, PushSocket), TransportError> {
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
    let init: HandshakeInitMessage = decode_frames(&init[init.len() - 1..])?;
    let ready_status = ReadyMessage {
        status: Some(STATUS_READY.to_owned()),
        ..hello
    };
    handshake
        .send(message(encode_frames(&ready_status)))
        .await?;
    let (Some(input_address), Some(output_address)) = (
        init.addresses.inputs.first(),
        init.addresses.outputs.first(),
    ) else {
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
    Ok((input, output))
}

/// A message for the output socket.
enum Outgoing {
    /// Encoded where it was made: a control reply, the shutdown sentinel.
    Frames(Vec<Bytes>),
    /// One round's outputs and the scheduler's load, encoded on the I/O
    /// runtime's thread: at a large batch, encoding them is a sizable part
    /// of a round, which the loop then does not wait for.
    Batch(Vec<StreamedOutput>, Load, Option<ReadyLoadReport>),
    /// Confirm shutdown only after the preceding rows and this sentinel
    /// have all been sent on the socket.
    Shutdown(oneshot::Sender<()>),
}

impl Outgoing {
    /// The message's frames, with `engine_index` naming the producer.
    fn into_frames(self, engine_index: u16) -> (Vec<Bytes>, Option<oneshot::Sender<()>>) {
        match self {
            Outgoing::Frames(frames) => (frames, None),
            Outgoing::Shutdown(done) => (EngineOutput::Dead.to_frames(), Some(done)),
            Outgoing::Batch(outputs, load, ready_load) => {
                let mut batch = output_batch(outputs, engine_index, load);
                batch.ready_load = ready_load;
                (EngineOutput::Batch(Box::new(batch)).to_frames(), None)
            }
        }
    }
}

/// One producer (the control loop) and one socket writer. The Ready sender
/// latches the first failure before retiring any rows it could not publish.
#[derive(Clone)]
enum OutgoingSender {
    Legacy(async_mpsc::UnboundedSender<Outgoing>),
    Ready {
        queue: async_mpsc::Sender<Outgoing>,
        failure: watch::Sender<Option<ReadyOutputFailure>>,
    },
}

fn fail_route(failure: &watch::Sender<Option<ReadyOutputFailure>>, cause: ReadyOutputFailure) {
    if failure.send_if_modified(|state| {
        if state.is_some() {
            return false;
        }
        *state = Some(cause);
        true
    }) {
        tracing::error!(?cause, "Decode Ready frontend output route failed");
    }
}

impl OutgoingSender {
    fn send(&self, outgoing: Outgoing) {
        match self {
            Self::Legacy(queue) => {
                if queue.send(outgoing).is_err() {
                    tracing::warn!("frontend output channel closed");
                }
            }
            Self::Ready { queue, failure } => {
                if failure.borrow().is_some() {
                    return;
                }
                match queue.try_send(outgoing) {
                    Ok(()) => (),
                    // An empty load heartbeat can be refreshed by a later round.
                    Err(async_mpsc::error::TrySendError::Full(Outgoing::Batch(rows, _, _)))
                        if rows.is_empty() =>
                    {
                        ()
                    }
                    Err(async_mpsc::error::TrySendError::Full(_)) => {
                        fail_route(failure, ReadyOutputFailure::Overloaded)
                    }
                    Err(async_mpsc::error::TrySendError::Closed(_)) => {
                        fail_route(failure, ReadyOutputFailure::Disconnected)
                    }
                }
            }
        }
    }

    fn failed(&self) -> bool {
        matches!(self, Self::Ready { failure, .. } if failure.borrow().is_some())
    }
}

async fn push(output: &mut PushSocket, outgoing: Outgoing, engine_index: u16) -> bool {
    let (frames, shutdown) = outgoing.into_frames(engine_index);
    if let Err(error) = output.send(message(frames)).await {
        tracing::warn!(%error, "output send failed");
        return false;
    }
    if let Some(done) = shutdown {
        let _ = done.send(());
    }
    true
}

/// A Ready route bounds all batches, stage notices and control replies in
/// the same FIFO. The single socket write in flight is outside the queue.
fn spawn_output(
    runtime: &Runtime,
    mut output: PushSocket,
    engine_index: u16,
    ready_queue: Option<(usize, watch::Sender<Option<ReadyOutputFailure>>)>,
) -> OutgoingSender {
    if let Some((limit, failure)) = ready_queue {
        let (queue, mut rx) = async_mpsc::channel(limit);
        let socket_failure = failure.clone();
        runtime.spawn(async move {
            while let Some(outgoing) = rx.recv().await {
                if socket_failure.borrow().is_some() {
                    return;
                }
                if !push(&mut output, outgoing, engine_index).await {
                    fail_route(&socket_failure, ReadyOutputFailure::Disconnected);
                    return;
                }
            }
        });
        OutgoingSender::Ready { queue, failure }
    } else {
        let (queue, mut rx) = async_mpsc::unbounded_channel();
        runtime.spawn(async move {
            while let Some(outgoing) = rx.recv().await {
                if !push(&mut output, outgoing, engine_index).await {
                    return;
                }
            }
        });
        OutgoingSender::Legacy(queue)
    }
}

/// Called after the control loop and its device/transfer retirement have ended.
/// Keep the writer live until the last accepted output reaches the socket.
async fn drain_ready_output(
    queue: &async_mpsc::Sender<Outgoing>,
    deadline: Duration,
) -> Result<(), ReadyOutputFailure> {
    let (done, sent) = oneshot::channel();
    tokio::time::timeout(deadline, async {
        queue
            .send(Outgoing::Shutdown(done))
            .await
            .map_err(|_| ReadyOutputFailure::Disconnected)?;
        sent.await.map_err(|_| ReadyOutputFailure::Disconnected)
    })
    .await
    .map_err(|_| ReadyOutputFailure::DrainTimeout)?
}

/// Tell the frontend this engine is gone, so it fails what waits on it, and
/// close the sockets.
fn hang_up(
    outputs: &OutgoingSender,
    runtime: Option<Runtime>,
    failure_report: Option<tokio::task::JoinHandle<()>>,
) {
    let Some(runtime) = runtime else { return };
    let deadline = Duration::from_secs(1);
    match outputs {
        OutgoingSender::Ready { queue, failure } => runtime.block_on(async {
            if !outputs.failed() {
                if let Err(cause) = drain_ready_output(queue, deadline).await {
                    fail_route(failure, cause);
                }
            }
            if outputs.failed() {
                if let Some(report) = failure_report {
                    if !matches!(tokio::time::timeout(deadline, report).await, Ok(Ok(()))) {
                        tracing::error!("could not finish signaling the failed frontend route");
                    }
                }
            }
        }),
        OutgoingSender::Legacy(_) => {
            outputs.send(Outgoing::Frames(EngineOutput::Dead.to_frames()));
            runtime.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
        }
    }
    runtime.shutdown_timeout(deadline);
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
    ready_load_source: Option<(String, u64)>,
    requests: mpsc::Receiver<EngineRequest>,
    /// The input socket closed: the frontend is gone, and the socket does
    /// not reconnect.
    closed: bool,
    outputs: OutgoingSender,
    failure_report: Option<tokio::task::JoinHandle<()>>,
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
        let limit = ready.takes_ready_requests().then_some(64);
        Self::connect_with_ready_output_limit(
            handshake_address,
            engine_index,
            ready,
            init_timeout,
            limit,
        )
    }

    /// Register a scheduler, using its configured output backlog for a Ready replica.
    pub fn connect_with_ready_output_limit(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
        ready_output_limit: Option<usize>,
    ) -> Result<Self, TransportError> {
        if ready.takes_ready_requests() != ready_output_limit.is_some()
            || ready_output_limit
                .is_some_and(|limit| limit == 0 || limit > tokio::sync::Semaphore::MAX_PERMITS)
        {
            return Err(TransportError::ReadyOutputLimit);
        }
        let runtime = runtime("ts-transport")?;
        let (input, output) =
            runtime.block_on(dial(handshake_address, engine_index, &ready, init_timeout))?;
        let (mut to_frontend, mut input) = input.split();
        let mut failure_report = None;
        let ready_queue = ready_output_limit.map(|limit| {
            let (failure, mut observed) = watch::channel(None::<ReadyOutputFailure>);
            failure_report = Some(runtime.spawn(async move {
                if observed.changed().await.is_ok() {
                    let cause = (*observed.borrow_and_update()).expect("a terminal failure");
                    let frame = Bytes::from_static(cause.frame());
                    if let Err(error) = to_frontend.send(ZmqMessage::from(frame)).await {
                        tracing::error!(%error, "failed to signal the frontend on its control route");
                    }
                }
            }));
            (limit, failure)
        });
        let (request_tx, requests) = mpsc::channel();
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
        let outputs = spawn_output(&runtime, output, engine_index, ready_queue);
        Ok(Self {
            ready_load_source: ready.takes_ready_requests().then(|| (ready.instance_id, 0)),
            engine_index,
            requests,
            closed: false,
            failure_report,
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
        self.outputs.send(Outgoing::Frames(
            EngineOutput::ControlReply(reply).to_frames(),
        ));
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
        ready_outputs: Vec::new(),
        ready_load: None,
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
    let ready = outputs.iter().any(|output| output.ready_output.is_some());
    for output in outputs {
        if ready {
            batch.ready_outputs.push(output.ready_output);
        }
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
        self.closed || self.outputs.failed()
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, load: Load) {
        // Stamp on the control thread. Time in the socket queue ages this observation.
        let ready_load = self
            .ready_load_source
            .as_mut()
            .map(|(instance_id, version)| {
                *version = version
                    .checked_add(1)
                    .expect("Ready load version exhausted");
                ReadyLoadReport {
                    instance_id: instance_id.clone(),
                    report_version: *version,
                    observed_at_unix_ms: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .expect("system clock predates epoch")
                        .as_millis() as u64,
                    counts: load.ready_counts,
                }
            });
        self.outputs
            .send(Outgoing::Batch(outputs, load, ready_load));
    }

    fn admission(&mut self, mut reply: ts_wire::AdmissionReply) {
        reply.engine_index = self.engine_index;
        self.outputs
            .send(Outgoing::Frames(EngineOutput::Admission(reply).to_frames()));
    }

    fn admission_sealed(&mut self, mut reply: ts_wire::AdmissionSealReply) {
        reply.producer_engine_index = self.engine_index;
        if let Some(proof) = &mut reply.not_submitted {
            proof.producer_engine_index = self.engine_index;
            let native_proof = serde_json::to_string(proof)
                .expect("native closed-session proof contains only wire values");
            tracing::info!(event="request_admission_session_sealed", rid=%proof.session.rid,
                seal_id=%reply.seal_id, native_proof=%native_proof,
                "Native replica sealed an unsubmitted admission session with zero resources");
        }
        if let Some(error) = &reply.error {
            tracing::error!(event="request_admission_seal_failed", rid=%reply.session.rid,
                seal_id=%reply.seal_id, %error, "Native session could not certify absence");
        }
        self.outputs.send(Outgoing::Frames(
            EngineOutput::AdmissionSealed(Box::new(reply)).to_frames(),
        ));
    }

    fn retired(&mut self, mut receipt: ts_wire::RequestRetired) {
        receipt.producer_engine_index = self.engine_index;
        self.outputs.send(Outgoing::Frames(
            EngineOutput::Retired(Box::new(receipt)).to_frames(),
        ));
    }

    fn ready(&mut self, mut notice: ts_wire::ReadyNotice) {
        notice.producer_engine_index = Some(self.engine_index);
        let frames = EngineOutput::Ready(Box::new(notice)).to_frames();
        self.outputs.send(Outgoing::Frames(frames));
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
            self.outputs.send(Outgoing::Frames(frames));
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
        hang_up(
            &self.outputs,
            self.runtime.take(),
            self.failure_report.take(),
        );
    }
}

/// An EPD encode server's connection to its frontend: the first encode
/// rank's. It takes encode requests, each as its frames without the type
/// frame (`[payload, aux...]`), for the encode loop to decode and relay;
/// a control call is answered as one this server does not take, and any
/// other message is dropped.
pub struct EncodeIntake {
    messages: mpsc::Receiver<Vec<Bytes>>,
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
        let runtime = runtime("ts-encode-intake")?;
        let (mut input, output) =
            runtime.block_on(dial(handshake_address, engine_index, &ready, init_timeout))?;
        let outputs = spawn_output(&runtime, output, engine_index, None);
        let (incoming, messages) = mpsc::channel();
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
                    Some([REQ_TYPE_ENCODE]) => {
                        frames.remove(0);
                        if incoming.send(frames).is_err() {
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
                            replies.send(Outgoing::Frames(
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
            messages,
            outputs,
            runtime: Some(runtime),
        })
    }
}

impl Intake for EncodeIntake {
    fn receive(&mut self, wait: Duration) -> Vec<Vec<Bytes>> {
        let first = if wait.is_zero() {
            self.messages.try_recv().ok()
        } else {
            self.messages.recv_timeout(wait).ok()
        };
        first.into_iter().chain(self.messages.try_iter()).collect()
    }
}

impl Drop for EncodeIntake {
    fn drop(&mut self) {
        hang_up(&self.outputs, self.runtime.take(), None);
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
            ready_load_source: None,
            engine_index,
            requests,
            closed: false,
            failure_report: None,
            outputs: OutgoingSender::Legacy(outputs),
            askers: HashMap::new(),
            retries: Vec::new(),
            runtime: None,
        };
        (transport, request_tx, sent)
    }

    fn call(call_id: i64, method: &str, args: Vec<Value>) -> EngineRequest {
        EngineRequest::Call(Box::new(ControlCall {
            call_id,
            method: method.to_owned(),
            args,
        }))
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
            outputs.push(EngineOutput::from_frames(&outgoing.into_frames(2).0).unwrap());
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

    fn token_row() -> StreamedOutput {
        StreamedOutput {
            ready_output: None,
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
        }
    }

    #[tokio::test]
    async fn graceful_ready_shutdown_flushes_live_rows_or_reports_its_deadline() {
        let (queue, mut stalled) = async_mpsc::channel(1);
        assert!(queue
            .try_send(Outgoing::Batch(vec![token_row()], Load::default(), None))
            .is_ok());
        assert_eq!(
            drain_ready_output(&queue, Duration::ZERO).await,
            Err(ReadyOutputFailure::DrainTimeout)
        );
        let draining =
            tokio::spawn(async move { drain_ready_output(&queue, Duration::from_secs(5)).await });
        let (row, _) = stalled.recv().await.unwrap().into_frames(0);
        assert!(matches!(
            EngineOutput::from_frames(&row),
            Ok(EngineOutput::Batch(_))
        ));
        let (end, completion) = stalled.recv().await.unwrap().into_frames(0);
        assert_eq!(EngineOutput::from_frames(&end).unwrap(), EngineOutput::Dead);
        assert!(!draining.is_finished());
        completion.unwrap().send(()).unwrap();
        assert_eq!(draining.await.unwrap(), Ok(()));
    }

    #[test]
    fn stalled_ready_output_closes_the_route_and_keeps_cancellation_live() {
        let (mut transport, requests, _) = transport(2);
        let (queue, mut stalled) = async_mpsc::channel(2);
        let (failure, observed) = watch::channel(None);
        transport.outputs = OutgoingSender::Ready { queue, failure };
        transport.send(vec![token_row()], Load::default());
        transport.reply(flushed(true));
        transport.send(Vec::new(), Load::default());
        assert!(!transport.closed(), "a load heartbeat can be refreshed");
        transport.send(vec![token_row()], Load::default());
        // Neither the socket nor any consumer of the bounded queue has run.
        assert!(transport.closed());
        assert_eq!(*observed.borrow(), Some(ReadyOutputFailure::Overloaded));
        let cancel = EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: "r0".to_owned(),
            request_generation: 1,
            claim: None,
        }));
        requests.send(cancel.clone()).unwrap();
        assert_eq!(transport.receive(None), [cancel]);
        transport.send(vec![token_row()], Load::default());
        assert!(matches!(
            stalled.try_recv().unwrap(),
            Outgoing::Batch(_, _, _)
        ));
        assert!(matches!(stalled.try_recv().unwrap(), Outgoing::Frames(_)));
        assert!(stalled.try_recv().is_err());
        // Reading the queue later cannot reopen a failed attempt.
        transport.send(vec![token_row()], Load::default());
        assert!(stalled.try_recv().is_err());
    }

    #[test]
    fn a_round_s_outputs_go_out_with_the_engine_index_and_load() {
        let (mut transport, _requests, mut outputs) = transport(2);
        let output = token_row();
        let load = Load {
            num_running: 1,
            num_waiting: 3,
            kv_active_pages: 5,
            kv_total_pages: 64,
            kv_used_pages: 9,
            num_resident_tokens: 5_000_000_000,
            num_waiting_uncached_tokens: 3_000_000_000,
            ready_counts: Default::default(),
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
        assert_eq!(
            (batch.engine_index, batch.num_waiting, batch.kv_used_pages),
            (2, 3, 9)
        );
    }

    #[test]
    fn ready_heartbeats_stamp_the_source_before_output_queue_drain() {
        let (mut transport, _requests, mut outputs) = transport(2);
        transport.ready_load_source = Some(("worker-epoch".into(), 0));
        let counts = ts_wire::output::ReadyLoadCounts {
            landing_cleanup: 2,
            import_preparing: 3,
            executor_owned: 1,
            ..Default::default()
        };
        transport.send(
            Vec::new(),
            Load {
                ready_counts: counts,
                ..Load::default()
            },
        );
        transport.send(vec![token_row()], Load::default());
        let sampled = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let reports: Vec<_> = sent(&mut outputs)
            .into_iter()
            .map(|row| match row {
                EngineOutput::Batch(batch) => batch.ready_load.unwrap(),
                _ => panic!("expected load batch"),
            })
            .collect();
        assert_eq!(reports[0].instance_id, "worker-epoch");
        assert_eq!(reports[0].report_version, 1);
        assert_eq!(reports[1].report_version, 2);
        assert_eq!(reports[0].counts, counts);
        assert_eq!(reports[1].counts, Default::default());
        assert!((1..=sampled).contains(&reports[0].observed_at_unix_ms));
        assert!(
            (reports[0].observed_at_unix_ms..=sampled).contains(&reports[1].observed_at_unix_ms)
        );
    }

    #[test]
    fn a_closed_input_is_noticed_after_its_last_messages() {
        let (request_tx, requests) = mpsc::channel();
        let (outputs, _sent) = tokio::sync::mpsc::unbounded_channel();
        let mut transport = EngineTransport {
            ready_load_source: None,
            engine_index: 0,
            requests,
            closed: false,
            failure_report: None,
            outputs: OutgoingSender::Legacy(outputs),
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
