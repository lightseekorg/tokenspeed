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

//! A stand-in engine that speaks the engine side of the wire over real ZMQ
//! sockets, the way `ts-host` does, with a trivial scheduler:
//!
//! * a request with `max_new_tokens = n` gets `n` one-token outputs, the
//!   last finished with `"length"`;
//! * a request without `max_new_tokens` gets one token and then runs until
//!   it is aborted; `SilentScheduler` retires it without a terminal output.
//!
//! Generated token `k` of a request is `1000 * engine_index + k`, so tests
//! can tell which engine served a request.

#![allow(dead_code)]

use std::{
    collections::HashSet,
    sync::atomic::{AtomicU64, Ordering},
};

use bytes::Bytes;
use omq_tokio::{Message, Options, Socket, SocketType};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use ts_wire::{
    control::{FlushCacheReqOutput, IsSchedulerPausedReqOutput},
    decode_frames, encode_frames,
    handshake::STATUS_HELLO,
    handshake::STATUS_READY,
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineOutput,
    EngineRequest, HandshakeInitMessage, ReadyMessage, StrOrList,
};

/// A unique `ipc://` address per call, so tests run in parallel without
/// port races.
pub fn ipc_address(name: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "ts-client-test-{}-{name}-{n}.sock",
        std::process::id()
    ));
    format!("ipc://{}", path.display())
}

/// A running fake engine.
pub struct FakeEngine {
    /// Every message the engine received on its input socket, in order.
    pub received: mpsc::UnboundedReceiver<EngineRequest>,
    commands: mpsc::UnboundedSender<Command>,
    task: JoinHandle<()>,
    pub control_replies: std::sync::Arc<tokio::sync::Semaphore>,
}

enum Command {
    Shutdown,
    RawOutput(Vec<Bytes>, oneshot::Sender<()>),
    Output {
        rid: String,
        k: i64,
        finish: Option<String>,
        sent: oneshot::Sender<()>,
    },
    ReportLoad {
        sent: oneshot::Sender<()>,
    },
    DisconnectInput(oneshot::Sender<()>),
    PauseInput(bool, oneshot::Sender<()>),
}

impl FakeEngine {
    /// Inject an output frame through the real engine socket.
    pub async fn raw_output(&self, frames: Vec<Bytes>) {
        let (done, wait) = oneshot::channel();
        self.commands
            .send(Command::RawOutput(frames, done))
            .unwrap();
        wait.await.unwrap();
    }
    /// Send another step, including a delayed output for an aborted request.
    pub async fn output(&self, rid: &str, k: i64, finish: Option<&str>) {
        let (sent, wait) = oneshot::channel();
        self.commands
            .send(Command::Output {
                rid: rid.to_owned(),
                k,
                finish: finish.map(str::to_owned),
                sent,
            })
            .unwrap();
        wait.await.unwrap();
    }

    /// Publish an idle load report: the heartbeat that keeps a live engine
    /// fresh between requests, as the engine sends it: an empty batch with no
    /// request rows, carrying only the load snapshot.
    pub async fn report_load(&self) {
        let (sent, wait) = oneshot::channel();
        self.commands.send(Command::ReportLoad { sent }).unwrap();
        wait.await.unwrap();
    }

    /// Break only ingress, retaining the output connection for failure tests.
    pub async fn disconnect_input(&self) {
        let (done, wait) = oneshot::channel();
        self.commands.send(Command::DisconnectInput(done)).unwrap();
        wait.await.unwrap();
    }

    /// Stop reading input, so a full send queue to this engine stays full.
    pub async fn pause_input(&self, paused: bool) {
        let (done, wait) = oneshot::channel();
        self.commands
            .send(Command::PauseInput(paused, done))
            .unwrap();
        wait.await.unwrap();
    }

    /// Announce shutdown with the sentinel and stop serving.
    pub fn shut_down(&self) {
        let _ = self.commands.send(Command::Shutdown);
    }

    /// The next message the engine received.
    pub async fn next_received(&mut self) -> EngineRequest {
        tokio::time::timeout(std::time::Duration::from_secs(5), self.received.recv())
            .await
            .expect("engine received a message in time")
            .expect("engine running")
    }
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn options(index: u16) -> Options {
    Options::default().identity(index.to_le_bytes().to_vec())
}

fn single(payload: Vec<Bytes>) -> Message {
    Message::multipart(payload)
}

/// Start an engine that dials `handshake_address` as engine `index`,
/// reporting attention-DP rank `dp_rank` of `dp_size`.
pub fn start(handshake_address: &str, index: u16, dp_rank: i64, dp_size: i64) -> FakeEngine {
    start_as(handshake_address, index, dp_rank, dp_size, Role::Scheduler)
}

/// What a fake engine registers as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// A scheduler, which takes add, abort and control requests.
    Scheduler,
    /// A scheduler that sends no terminal output for a client abort.
    SilentScheduler,
    /// A scheduler whose control replies wait for explicit permits.
    GatedScheduler,
    /// Receives controls without sending any replies.
    UnansweredScheduler,
    /// A scheduler that registers but never connects its output.
    OutputlessScheduler,
    /// An EPD encode server, which takes encode requests only.
    Encoder,
}

struct EngineConfig {
    index: u16,
    dp_rank: i64,
    dp_size: i64,
    role: Role,
}

/// [`start`] as `role`.
pub fn start_as(
    handshake_address: &str,
    index: u16,
    dp_rank: i64,
    dp_size: i64,
    role: Role,
) -> FakeEngine {
    let (received_tx, received) = mpsc::unbounded_channel();
    let (commands, commands_rx) = mpsc::unbounded_channel();
    let control_replies = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let reply_gate = control_replies.clone();
    let handshake_address = handshake_address.to_owned();
    let task = tokio::spawn(async move {
        run(
            handshake_address,
            EngineConfig {
                index,
                dp_rank,
                dp_size,
                role,
            },
            received_tx,
            commands_rx,
            reply_gate,
        )
        .await;
    });
    FakeEngine {
        received,
        commands,
        task,
        control_replies,
    }
}

async fn run(
    handshake_address: String,
    config: EngineConfig,
    received: mpsc::UnboundedSender<EngineRequest>,
    mut commands: mpsc::UnboundedReceiver<Command>,
    control_replies: std::sync::Arc<tokio::sync::Semaphore>,
) {
    let EngineConfig {
        index,
        dp_rank,
        dp_size,
        role,
    } = config;
    let handshake = Socket::new(SocketType::Dealer, options(index));
    handshake.connect(handshake_address.as_str()).await.unwrap();
    let hello = ReadyMessage {
        status: Some(STATUS_HELLO.to_owned()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
        engine_count: None,
    };
    handshake.send(single(encode_frames(&hello))).await.unwrap();
    let init: Vec<Bytes> = handshake.recv().await.unwrap().iter().collect();
    let init: HandshakeInitMessage = decode_frames(&init[init.len() - 1..]).unwrap();
    let ready = ReadyMessage {
        status: Some(STATUS_READY.to_owned()),
        ..hello
    };
    handshake.send(single(encode_frames(&ready))).await.unwrap();

    let input = Socket::new(SocketType::Dealer, options(index));
    input.connect(&init.addresses.inputs[0]).await.unwrap();
    let mut registration = EngineCoreReadyResponse {
        max_model_len: 4096,
        data_parallel_size: dp_size,
        data_parallel_rank: dp_rank,
        ..Default::default()
    };
    match role {
        Role::Scheduler
        | Role::SilentScheduler
        | Role::GatedScheduler
        | Role::UnansweredScheduler
        | Role::OutputlessScheduler => registration.declare_scheduler(),
        Role::Encoder => registration.declare_encoder(),
    }
    input
        .send(single(encode_frames(&registration)))
        .await
        .unwrap();
    if role == Role::OutputlessScheduler {
        std::future::pending::<()>().await;
    }
    // The shutdown notice goes out before the socket closes.
    let output = Socket::new(
        SocketType::Push,
        Options::default().linger(std::time::Duration::from_secs(5)),
    );
    output.connect(&init.addresses.outputs[0]).await.unwrap();

    let mut running: HashSet<String> = HashSet::new();
    let mut input = Some(input);
    let mut input_paused = false;
    loop {
        let frames = tokio::select! {
            message = async {
                match &mut input {
                    Some(input) if !input_paused => input.recv().await,
                    _ => std::future::pending().await,
                }
            } => message.unwrap().iter().collect::<Vec<Bytes>>(),
            Some(command) = commands.recv() => {
                match command {
                    Command::RawOutput(frames, done) => {
                        output.send(single(frames)).await.unwrap();
                        let _ = done.send(());
                    }
                    Command::Shutdown => {
                        output.send(single(EngineOutput::Dead.to_frames())).await.unwrap();
                        return;
                    }
                    Command::Output { rid, k, finish, sent } => {
                        if finish.is_some() {
                            running.remove(&rid);
                        }
                        output.send(single(step(index, &rid, k, finish.as_deref(), 3, &running, false))).await.unwrap();
                        let _ = sent.send(());
                    }
                    Command::ReportLoad { sent } => {
                        output
                            .send(single(load_batch(index, &running)))
                            .await
                            .unwrap();
                        let _ = sent.send(());
                    }
                    Command::DisconnectInput(done) => {
                        input.take();
                        let _ = done.send(());
                    }
                    Command::PauseInput(paused, done) => {
                        input_paused = paused;
                        let _ = done.send(());
                    }
                }
                continue;
            }
        };
        let request = EngineRequest::from_frames(&frames).unwrap();
        let _ = received.send(request.clone());
        match request {
            EngineRequest::Add(request) => {
                let Some(StrOrList::One(rid)) = request.rid else {
                    panic!("request without a rid");
                };
                let prompt = request.input_ids.map_or(0, |ids| ids.len() as i64);
                let steps = request.sampling_params.max_new_tokens;
                running.insert(rid.clone());
                for k in 1..=steps.unwrap_or(1) {
                    let finished = steps == Some(k);
                    if finished {
                        running.remove(&rid);
                    }
                    let batch = step(
                        index,
                        &rid,
                        k,
                        finished.then_some("length"),
                        prompt,
                        &running,
                        request.return_logprob,
                    );
                    output.send(single(batch)).await.unwrap();
                }
            }
            EngineRequest::Abort(rids) => {
                for rid in rids {
                    if running.remove(&rid) && role != Role::SilentScheduler {
                        let batch = step(index, &rid, 2, Some("abort"), 0, &running, false);
                        output.send(single(batch)).await.unwrap();
                    }
                }
            }
            // A flush succeeds on engine 0 only; nothing else is paused.
            EngineRequest::Control(request) => {
                if role == Role::UnansweredScheduler {
                    continue;
                }
                if role == Role::GatedScheduler {
                    control_replies.acquire().await.unwrap().forget();
                }
                let reply = match *request {
                    ControlRequest::FlushCache(_) => {
                        ControlOutput::FlushCache(FlushCacheReqOutput {
                            rid: None,
                            http_worker_ipc: None,
                            success: index == 0,
                        })
                    }
                    ControlRequest::IsSchedulerPaused(_) => {
                        ControlOutput::IsSchedulerPaused(IsSchedulerPausedReqOutput {
                            rid: None,
                            http_worker_ipc: None,
                            is_paused: false,
                        })
                    }
                    other => panic!("no fake reply to {}", other.tag()),
                };
                output
                    .send(single(EngineOutput::Control(Box::new(reply)).to_frames()))
                    .await
                    .unwrap();
            }
            // Recorded above; nothing answers them.
            EngineRequest::Call(_) | EngineRequest::Encode(_) => {}
        }
    }
}

fn step(
    index: u16,
    rid: &str,
    k: i64,
    finish: Option<&str>,
    prompt: i64,
    running: &HashSet<String>,
    return_logprob: bool,
) -> Vec<Bytes> {
    let token = 1000 * i32::from(index) + k as i32;
    EngineOutput::Batch(Box::new(BatchTokenIDOutSlim {
        output_full_vocab_topk: Vec::new(),
        rids: Some(vec![rid.to_owned()]),
        output_ids: vec![if finish == Some("abort") {
            vec![]
        } else {
            vec![token]
        }],
        finished_reasons: vec![finish.unwrap_or("").to_owned()],
        prompt_tokens: vec![prompt],
        completion_tokens: vec![k],
        cached_tokens: vec![prompt / 2],
        output_token_logprobs_val: vec![if return_logprob {
            vec![-(k as f64) / 10.0]
        } else {
            vec![]
        }],
        output_token_logprobs_idx: vec![if return_logprob { vec![token] } else { vec![] }],
        output_token_cumulative_probs_val: if return_logprob {
            vec![vec![k as f64 / 10.0]]
        } else {
            vec![]
        },
        engine_index: i64::from(index),
        num_running: running.len() as i64,
        num_waiting: 0,
        kv_active_pages: 0,
        kv_total_pages: 100,
        kv_used_pages: 7,
        num_resident_tokens: Some(if running.is_empty() { 0 } else { prompt + k }),
        num_waiting_uncached_tokens: Some(0),
        estimated_running_prefill_tokens: None,
        estimated_prefill_token_rate: None,
        finish_reason_details: vec![None],
        spec_verify_ct: vec![k - 1],
        accept_draft_tokens: vec![],
        input_token_logprobs_val: vec![],
        input_token_logprobs_idx: vec![],
        input_top_logprobs_val: vec![],
        input_top_logprobs_idx: vec![],
        output_top_logprobs_val: vec![],
        output_top_logprobs_idx: vec![],
        reasoning_tokens: vec![k * 10],
        request_timing: vec![],
    }))
    .to_frames()
}

/// One idle heartbeat: an empty batch carrying only the load snapshot, the
/// shape `ts-control`'s `output_batch(Vec::new(), ..)` produces.
pub fn load_batch(index: u16, running: &HashSet<String>) -> Vec<Bytes> {
    EngineOutput::Batch(Box::new(BatchTokenIDOutSlim {
        rids: Some(Vec::new()),
        output_ids: Vec::new(),
        finished_reasons: Vec::new(),
        prompt_tokens: Vec::new(),
        completion_tokens: Vec::new(),
        cached_tokens: Vec::new(),
        output_token_logprobs_val: Vec::new(),
        output_token_logprobs_idx: Vec::new(),
        engine_index: i64::from(index),
        num_running: running.len() as i64,
        num_waiting: 0,
        kv_active_pages: 0,
        kv_total_pages: 100,
        kv_used_pages: 7,
        num_resident_tokens: Some(0),
        num_waiting_uncached_tokens: Some(0),
        estimated_running_prefill_tokens: None,
        estimated_prefill_token_rate: None,
        finish_reason_details: Vec::new(),
        spec_verify_ct: Vec::new(),
        accept_draft_tokens: Vec::new(),
        input_token_logprobs_val: Vec::new(),
        input_token_logprobs_idx: Vec::new(),
        input_top_logprobs_val: Vec::new(),
        input_top_logprobs_idx: Vec::new(),
        output_top_logprobs_val: Vec::new(),
        output_top_logprobs_idx: Vec::new(),
        output_token_cumulative_probs_val: Vec::new(),
        reasoning_tokens: Vec::new(),
        request_timing: Vec::new(),
        output_full_vocab_topk: Vec::new(),
    }))
    .to_frames()
}
