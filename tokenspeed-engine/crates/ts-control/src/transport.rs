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
    time::{Duration, Instant},
};

use bytes::Bytes;
use omq_tokio::{Message, Options, Socket, SocketType};
use tokio::{
    runtime::Runtime,
    sync::{OwnedSemaphorePermit, Semaphore},
};
use ts_wire::{
    control::ControlReplySlim,
    decode_frames, encode_frames,
    frames::{
        EncodeInputsReleased, REQ_TYPE_CONTROL, REQ_TYPE_ENCODE, REQ_TYPE_ENCODE_TRACKED,
        REQ_TYPE_ENCODE_WITHDRAW,
    },
    handshake::{EncoderCapacity, EncoderInit, EncoderReady, STATUS_HELLO, STATUS_READY},
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineOutput,
    EngineRequest, HandshakeInitMessage, ReadyMessage,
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
    Zmq(#[from] omq_tokio::Error),
    /// A handshake message did not decode.
    #[error("wire: {0}")]
    Wire(#[from] ts_wire::Error),
    /// The frontend did not answer HELLO in time.
    #[error("the frontend sent no INIT within {0:?}")]
    InitTimeout(Duration),
    /// The frontend's INIT named no input or output address.
    #[error("INIT carried no input or output address")]
    NoAddresses,
    /// The frontend accepted no connection at an address its INIT named
    /// within the init timeout.
    #[error("no connection to the frontend at {address} within {timeout:?}")]
    ConnectTimeout {
        /// The address the INIT named.
        address: String,
        /// How long the engine waited.
        timeout: Duration,
    },
    /// The I/O runtime could not start.
    #[error("starting the transport runtime: {0}")]
    Runtime(#[from] std::io::Error),
}

/// How long the dropped handshake socket keeps trying to deliver READY.
const HANDSHAKE_LINGER: Duration = Duration::from_secs(5);

/// Options for a socket the frontend routes to by `identity`. Messages
/// carry one aux frame per tensor, so the part count is not capped. The
/// frontend is trusted: a size limit lets each large body be allocated
/// once, at its announced size, instead of grown as it arrives.
fn options(identity: [u8; 2]) -> Options {
    Options::default()
        .identity(identity.to_vec())
        .max_message_parts(None)
        .max_message_size(usize::MAX)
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
/// `init_timeout` bounds the wait for INIT, and then the wait for the
/// connections to the addresses it names.
async fn dial(
    handshake_address: &str,
    engine_index: u16,
    ready: &EngineCoreReadyResponse,
    init_timeout: Duration,
    capacity: Option<EncoderCapacity>,
    input_options: Options,
) -> Result<(Input, Socket, bool), TransportError> {
    let identity = ts_wire::engine_identity(engine_index);
    let handshake = Socket::new(
        SocketType::Dealer,
        options(identity).linger(HANDSHAKE_LINGER),
    );
    handshake.connect(handshake_address).await?;
    let hello = ReadyMessage {
        status: Some(STATUS_HELLO.to_owned()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
        engine_count: Some(ready.data_parallel_size),
    };
    handshake
        .send(Message::multipart(encode_frames(&hello)))
        .await?;
    let init = tokio::time::timeout(init_timeout, handshake.recv())
        .await
        .map_err(|_| TransportError::InitTimeout(init_timeout))??;
    let init: Vec<Bytes> = init.iter().collect();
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
    handshake.send(Message::multipart(status)).await?;
    let (Some(input_address), Some(output_address)) =
        (addresses.inputs.first(), addresses.outputs.first())
    else {
        return Err(TransportError::NoAddresses);
    };

    // A socket's connect only starts dialing, and only a connection that
    // completed its handshake reports its end. Wait for both, so a frontend
    // gone after its INIT fails the registration instead of leaving the
    // engine serving no one. Register last: the frontend notices a lost
    // engine by its output connection, so an engine it accepted needs one.
    let connected_by = Instant::now() + init_timeout;
    let output = Socket::new(SocketType::Push, Options::default());
    output.connect(output_address).await?;
    let input = Socket::new(SocketType::Dealer, input_options);
    input.connect(input_address).await?;
    connected(&input, input_address, connected_by, init_timeout).await?;
    let input = Input::new(input);
    connected(&output, output_address, connected_by, init_timeout).await?;
    input
        .socket
        .send(Message::multipart(encode_frames(ready)))
        .await?;
    tracing::info!(
        engine_index,
        input_address,
        output_address,
        "connected to the frontend"
    );
    Ok((input, output, tracked))
}

/// Wait until `socket` completed its handshake with the frontend at
/// `address`, giving up at `deadline`, `timeout` after INIT.
async fn connected(
    socket: &Socket,
    address: &str,
    deadline: Instant,
    timeout: Duration,
) -> Result<(), TransportError> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    match socket.wait_connected(1, remaining).await {
        Ok(_) => Ok(()),
        Err(omq_tokio::Error::Timeout) => Err(TransportError::ConnectTimeout {
            address: address.to_owned(),
            timeout,
        }),
        Err(error) => Err(error.into()),
    }
}

/// The engine's input socket. A restarted frontend binds new addresses,
/// so the input ends with the connection to the frontend.
struct Input {
    socket: Socket,
    /// Finishes once the connection to the frontend is gone.
    frontend_left: tokio::task::JoinHandle<()>,
    ended: bool,
}

impl Input {
    /// Take over `socket`, which is connected to the frontend. Watching
    /// starts now, before anything else can delay it past a reconnect.
    fn new(socket: Socket) -> Self {
        Self {
            frontend_left: tokio::spawn(frontend_left(socket.clone())),
            socket,
            ended: false,
        }
    }

    /// The next message's frames; `None` once the connection to the
    /// frontend ended and what arrived before it is delivered.
    async fn recv(&mut self) -> Option<Vec<Bytes>> {
        if !self.ended {
            tokio::select! {
                biased;
                received = self.socket.recv() => {
                    return match received {
                        Ok(message) => Some(message.iter().collect()),
                        Err(error) => {
                            tracing::warn!(%error, "input socket closed");
                            None
                        }
                    };
                }
                _ = &mut self.frontend_left => {
                    tracing::warn!("the connection to the frontend ended");
                    self.ended = true;
                }
            }
        }
        let message = self.socket.try_recv().ok()?;
        Some(message.iter().collect())
    }
}

impl Drop for Input {
    /// The task holds the socket too, so it must not outlive the input.
    fn drop(&mut self) {
        self.frontend_left.abort();
    }
}

/// Wait until a connection `socket` has now is gone. The socket keeps a
/// connection that ended until every message from it is queued.
async fn frontend_left(socket: Socket) {
    let mut connected: Option<Vec<u64>> = None;
    loop {
        let seen = socket.connections_generation();
        let Ok(current) = socket.connections().await else {
            return;
        };
        let current: Vec<u64> = current.iter().map(|now| now.connection_id).collect();
        let connected = connected.get_or_insert_with(|| current.clone());
        if connected.is_empty() || connected.iter().any(|id| !current.contains(id)) {
            return;
        }
        if socket.connections_changed(seen).await.is_err() {
            return;
        }
    }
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

/// Push every message from the returned channel on `output`, as engine
/// `engine_index`'s.
fn spawn_output(runtime: &Runtime, output: Socket, engine_index: u16) -> OutgoingSender {
    let (outputs, mut output_rx) = tokio::sync::mpsc::unbounded_channel::<Outgoing>();
    runtime.spawn(async move {
        while let Some(outgoing) = output_rx.recv().await {
            let frames = outgoing.into_frames(engine_index);
            if let Err(error) = output.send(Message::multipart(frames)).await {
                tracing::warn!(%error, "output send failed");
                return;
            }
            // The socket's driver shares this runtime's one worker: let it
            // write this batch before the next one is encoded.
            tokio::task::yield_now().await;
        }
    });
    outputs
}

/// Tell the frontend this engine is gone, so it fails what waits on it, and
/// close the sockets.
fn hang_up(outputs: &OutgoingSender, runtime: Option<Runtime>) {
    let _ = outputs.send(Outgoing::Frames(EngineOutput::Dead.to_frames()));
    if let Some(runtime) = runtime {
        // Give the sentinel a moment to leave before the sockets close.
        runtime.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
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
    /// The input ended: the frontend is gone.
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
    /// and register with `ready`. `init_timeout` bounds the wait for the
    /// frontend's INIT, and then the wait for the connections to the
    /// addresses it names.
    pub fn connect(
        handshake_address: &str,
        engine_index: u16,
        ready: EngineCoreReadyResponse,
        init_timeout: Duration,
    ) -> Result<Self, TransportError> {
        let runtime = runtime("ts-transport")?;
        let (mut input, output, _) = runtime.block_on(dial(
            handshake_address,
            engine_index,
            &ready,
            init_timeout,
            None,
            options(ts_wire::engine_identity(engine_index)),
        ))?;

        let (request_tx, requests) = mpsc::channel();
        runtime.spawn(async move {
            while let Some(frames) = input.recv().await {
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
        let outputs = spawn_output(&runtime, output, engine_index);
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
        hang_up(&self.outputs, self.runtime.take());
    }
}

// Limit the socket-to-loop backlog and the bytes put in one TP exchange.
// One large inline video can travel alone. Small descriptors still take a
// full unit so a burst cannot queue an unlimited number of them.
const INTAKE_UNITS: usize = 1024;
const INTAKE_UNIT_BYTES: usize = 64 << 10;

/// Messages the input socket reads ahead of the intake. The units do not
/// count these, and one inline video can be large.
const INTAKE_READ_AHEAD: u32 = 1;

fn intake_units(frames: &[Bytes]) -> u32 {
    let bytes = frames.iter().map(Bytes::len).sum::<usize>();
    bytes.div_ceil(INTAKE_UNIT_BYTES).clamp(1, INTAKE_UNITS) as u32
}

/// An EPD encode server's connection to its frontend: the first encode
/// rank's. Legacy requests carry just their payload frames for the
/// loop to decode. Tracked inputs retain their ticket envelope;
/// a control call is answered as one this server does not take, and any
/// other message is dropped.
pub struct EncodeIntake {
    engine_index: u16,
    messages: mpsc::Receiver<(Vec<Bytes>, OwnedSemaphorePermit)>,
    /// The input ended and every message from it is taken.
    ended: bool,
    outputs: OutgoingSender,
    runtime: Option<Runtime>,
}

impl EncodeIntake {
    /// Connect as engine `engine_index` to the frontend's handshake socket
    /// and register with `ready`. `init_timeout` bounds the wait for the
    /// frontend's INIT, and then the wait for the connections to the
    /// addresses it names.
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
            options(ts_wire::engine_identity(engine_index)).recv_hwm(INTAKE_READ_AHEAD),
        ))?;
        let outputs = spawn_output(&runtime, output, engine_index);
        let (incoming, messages) = mpsc::channel();
        let capacity = std::sync::Arc::new(Semaphore::new(INTAKE_UNITS));
        let replies = outputs.clone();
        runtime.spawn(async move {
            while let Some(mut frames) = input.recv().await {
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
                        let permit = capacity
                            .clone()
                            .acquire_many_owned(intake_units(&frames))
                            .await
                            .expect("intake semaphore is never closed");
                        if incoming.send((frames, permit)).is_err() {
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
            ended: false,
            outputs,
            runtime: Some(runtime),
        })
    }
}

impl Intake for EncodeIntake {
    fn ended(&self) -> bool {
        self.ended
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
            self.messages.try_recv().map_err(|error| match error {
                mpsc::TryRecvError::Empty => mpsc::RecvTimeoutError::Timeout,
                mpsc::TryRecvError::Disconnected => mpsc::RecvTimeoutError::Disconnected,
            })
        } else {
            self.messages.recv_timeout(wait)
        };
        if matches!(first, Err(mpsc::RecvTimeoutError::Disconnected)) && !self.ended {
            self.ended = true;
            tracing::error!(
                engine_index = self.engine_index,
                "the frontend's input socket closed; the encode server stops"
            );
        }
        // Keep the permits until the entire batch has been selected.
        let batch: Vec<_> = first.into_iter().chain(self.messages.try_iter()).collect();
        batch.into_iter().map(|(frames, _)| frames).collect()
    }
}

impl Drop for EncodeIntake {
    fn drop(&mut self) {
        hang_up(&self.outputs, self.runtime.take());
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
    fn encode_intake_holds_capacity_until_handoff() {
        let (incoming, messages) = mpsc::channel();
        let (outputs, _sent) = tokio::sync::mpsc::unbounded_channel();
        let mut intake = EncodeIntake {
            engine_index: 0,
            messages,
            ended: false,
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
            incoming.send((message, permit)).unwrap();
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
