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
//!   it is aborted, which finishes it with `"abort"`.
//!
//! Generated token `k` of a request is `1000 * engine_index + k`, so tests
//! can tell which engine served a request.

#![allow(dead_code)]

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use bytes::Bytes;
use tokio::{sync::mpsc, task::JoinHandle};
use ts_wire::{
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineOutput,
    EngineRequest, HandshakeInitMessage, ReadyMessage, StrOrList,
    control::{FlushCacheReqOutput, IsSchedulerPausedReqOutput},
    decode_frames, encode_frames,
    handshake::STATUS_HELLO,
    handshake::STATUS_READY,
};
use zeromq::{
    DealerSocket, PushSocket, Socket, SocketOptions, SocketRecv, SocketSend, ZmqMessage,
    util::PeerIdentity,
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
    push: mpsc::UnboundedSender<Vec<Bytes>>,
    index: u16,
    admission_nonces: Arc<Mutex<HashMap<String, String>>>,
    kill: mpsc::UnboundedSender<Option<ts_wire::frames::ReadyOutputFailure>>,
    task: JoinHandle<()>,
}

impl FakeEngine {
    pub fn admission_reply(&self, rid: &str, status: &str) {
        let nonce = self.admission_nonces.lock().unwrap()[rid].clone();
        self.admission_reply_with_nonce(rid, &nonce, status);
    }

    pub fn admission_reply_with_nonce(&self, rid: &str, attempt_nonce: &str, status: &str) {
        self.push
            .send(
                EngineOutput::Admission(ts_wire::AdmissionReply {
                    rid: rid.to_owned(),
                    engine_index: self.index,
                    attempt_nonce: attempt_nonce.to_owned(),
                    status: status.to_owned(),
                    message: None,
                    native_admission_id: None,
                })
                .to_frames(),
            )
            .unwrap();
    }

    pub fn admission_installed(&self, rid: &str, admission: u64) {
        let attempt_nonce = self.admission_nonces.lock().unwrap()[rid].clone();
        self.push
            .send(
                EngineOutput::Admission(ts_wire::AdmissionReply {
                    rid: rid.to_owned(),
                    engine_index: self.index,
                    attempt_nonce,
                    status: "accepted".into(),
                    message: None,
                    native_admission_id: Some(admission),
                })
                .to_frames(),
            )
            .unwrap();
    }

    pub fn retirement_started(&self, rid: &str, nonce: &str, admission: u64) {
        self.push
            .send(
                EngineOutput::Admission(ts_wire::AdmissionReply {
                    rid: rid.to_owned(),
                    engine_index: self.index,
                    attempt_nonce: nonce.to_owned(),
                    status: "retirement_started".into(),
                    message: None,
                    native_admission_id: Some(admission),
                })
                .to_frames(),
            )
            .unwrap();
    }

    pub fn admission_sealed(&self, reply: ts_wire::AdmissionSealReply) {
        self.push
            .send(EngineOutput::AdmissionSealed(Box::new(reply)).to_frames())
            .unwrap();
    }

    pub fn retired(&self, mut receipt: ts_wire::RequestRetired) {
        receipt.producer_engine_index = self.index;
        self.push
            .send(EngineOutput::Retired(Box::new(receipt)).to_frames())
            .unwrap();
    }

    pub fn token(&self, rid: &str, finish: Option<&str>) {
        let row = step(self.index, rid, 1, finish, 3, &HashSet::new(), false);
        self.push
            .send(EngineOutput::Batch(Box::new(row)).to_frames())
            .unwrap();
    }

    pub fn control_reply(&self, reply: ControlOutput) {
        self.push
            .send(EngineOutput::Control(Box::new(reply)).to_frames())
            .unwrap();
    }
    /// Deliver an engine stage on its real output socket.
    pub fn notice(&self, kind: &str, claim: &ts_wire::ReadyClaim) {
        self.ready_notice(ts_wire::ReadyNotice {
            kind: kind.to_owned(),
            claim: claim.clone(),
            reply_route: "test-route".to_owned(),
            prefix_end_seq: 1,
            migration: None,
            producer_engine_index: None,
            retirement_nonce: None,
        });
    }

    pub fn ready_notice(&self, mut notice: ts_wire::ReadyNotice) {
        notice.producer_engine_index = Some(self.index);
        self.push
            .send(EngineOutput::Ready(Box::new(notice)).to_frames())
            .unwrap();
    }

    pub fn load_report(&self, ready_load: Option<ts_wire::output::ReadyLoadReport>, running: i64) {
        let mut row = step(self.index, "load-probe", 1, None, 3, &HashSet::new(), false);
        row.ready_load = ready_load;
        row.num_running = running;
        self.push
            .send(EngineOutput::Batch(Box::new(row)).to_frames())
            .unwrap();
    }

    pub fn ready_token(&self, claim: &ts_wire::ReadyClaim, sequence: i64, finish: Option<&str>) {
        let mut row = step(
            self.index,
            &claim.rid,
            sequence,
            finish,
            3,
            &HashSet::new(),
            false,
        );
        row.ready_outputs = vec![Some(ts_wire::ReadyOutputIdentity {
            request_generation: claim.request_generation,
            claim: Some(claim.clone()),
        })];
        self.push
            .send(EngineOutput::Batch(Box::new(row)).to_frames())
            .unwrap();
    }

    pub fn unbound_ready_abort(&self, claim: &ts_wire::ReadyClaim) {
        let mut row = step(
            self.index,
            &claim.rid,
            1,
            Some("abort"),
            3,
            &HashSet::new(),
            false,
        );
        row.ready_outputs = vec![Some(ts_wire::ReadyOutputIdentity {
            request_generation: claim.request_generation,
            claim: None,
        })];
        self.push
            .send(EngineOutput::Batch(Box::new(row)).to_frames())
            .unwrap();
    }

    /// Announce shutdown with the sentinel and stop serving.
    pub fn shut_down(&self) {
        let _ = self.kill.send(None);
    }

    pub fn fail_output(&self, cause: ts_wire::frames::ReadyOutputFailure) {
        self.kill.send(Some(cause)).unwrap();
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

fn options(index: u16) -> SocketOptions {
    let mut options = SocketOptions::default();
    options.peer_identity(PeerIdentity::try_from(index.to_le_bytes().to_vec()).unwrap());
    options
}

fn single(payload: Vec<Bytes>) -> ZmqMessage {
    ZmqMessage::try_from(payload).unwrap()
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
    /// An older scheduler without authoritative TryAdd.
    LegacyScheduler,
    /// The first atomic protocol, which did not bind replies to attempts.
    UncorrelatedScheduler,
    /// A peer claiming v2 but declaring a nonce-free positional layout.
    AtomicWithoutNonce(&'static str),
    /// An EPD encode server, which takes encode requests only.
    Encoder,
    /// A Decode worker whose Ready stages and output are driven by the test.
    Ready(&'static str),
    /// A receipt-capable Ready peer with explicitly test-driven native outcomes.
    RetirementReady(&'static str),
    /// A Ready peer exposing the explicit closed-session protocol.
    SealableRetirementReady(&'static str),
    /// Ordinary P session support without Ready executor controls.
    SessionPrefill(&'static str),
    /// An incompatible Add layout is never accepted by a scoped client.
    SessionPrefillOldLayout(&'static str),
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
    let (kill, kill_rx) = mpsc::unbounded_channel();
    let (push, push_rx) = mpsc::unbounded_channel();
    let handshake_address = handshake_address.to_owned();
    let admission_nonces = Arc::new(Mutex::new(HashMap::new()));
    let observed_nonces = admission_nonces.clone();
    let task = tokio::spawn(async move {
        run(
            handshake_address,
            index,
            dp_rank,
            dp_size,
            role,
            observed_nonces,
            received_tx,
            push_rx,
            kill_rx,
        )
        .await;
    });
    FakeEngine {
        received,
        push,
        index,
        admission_nonces,
        kill,
        task,
    }
}

async fn run(
    handshake_address: String,
    index: u16,
    dp_rank: i64,
    dp_size: i64,
    role: Role,
    admission_nonces: Arc<Mutex<HashMap<String, String>>>,
    received: mpsc::UnboundedSender<EngineRequest>,
    mut push: mpsc::UnboundedReceiver<Vec<Bytes>>,
    mut kill: mpsc::UnboundedReceiver<Option<ts_wire::frames::ReadyOutputFailure>>,
) {
    let mut handshake = DealerSocket::with_options(options(index));
    handshake.connect(&handshake_address).await.unwrap();
    let hello = ReadyMessage {
        status: Some(STATUS_HELLO.to_owned()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
        engine_count: None,
    };
    handshake.send(single(encode_frames(&hello))).await.unwrap();
    let init = handshake.recv().await.unwrap().into_vec();
    let init: HandshakeInitMessage = decode_frames(&init[init.len() - 1..]).unwrap();
    let ready = ReadyMessage {
        status: Some(STATUS_READY.to_owned()),
        ..hello
    };
    handshake.send(single(encode_frames(&ready))).await.unwrap();

    let mut input = DealerSocket::with_options(options(index));
    input.connect(&init.addresses.inputs[0]).await.unwrap();
    let mut registration = EngineCoreReadyResponse {
        max_model_len: 4096,
        data_parallel_size: dp_size,
        data_parallel_rank: dp_rank,
        ..Default::default()
    };
    match role {
        Role::Scheduler => {
            registration.declare_scheduler();
            registration
                .request_types
                .push(ts_wire::frames::REQUEST_TRY_ADD.to_owned());
        }
        Role::LegacyScheduler => {
            registration.declare_scheduler();
            registration
                .request_types
                .retain(|kind| kind != ts_wire::frames::REQUEST_TRY_ADD);
        }
        Role::UncorrelatedScheduler => {
            registration.declare_scheduler();
            registration.request_types.push("try_add".to_owned());
        }
        Role::AtomicWithoutNonce(layout) => {
            registration.declare_scheduler();
            registration
                .request_types
                .push(ts_wire::frames::REQUEST_TRY_ADD.to_owned());
            registration
                .positional_layouts
                .0
                .iter_mut()
                .find(|(name, _)| name == layout)
                .unwrap()
                .1
                .retain(|field| field != "attempt_nonce");
        }
        Role::Encoder => registration.declare_encoder(),
        Role::SessionPrefill(_) | Role::SessionPrefillOldLayout(_) => registration.declare_scheduler(),
        Role::Ready(instance)
        | Role::RetirementReady(instance)
        | Role::SealableRetirementReady(instance) => {
            registration.declare_scheduler();
            registration.instance_id = instance.to_owned();
            registration.request_types.extend(
                [
                    ts_wire::frames::REQUEST_TRY_ADD,
                    ts_wire::frames::REQUEST_EXECUTOR_ACCEPTED,
                    ts_wire::frames::REQUEST_READY_PAUSE,
                    ts_wire::frames::REQUEST_READY_CANCEL,
                ]
                .map(str::to_owned),
            );
        }
    }
    if let Role::RetirementReady(instance) | Role::SealableRetirementReady(instance)
        | Role::SessionPrefill(instance) | Role::SessionPrefillOldLayout(instance) = role {
        registration
            .request_types
            .push("request_retirement_v1".into());
        registration.retirement_instance_id = instance.into();
        registration.retirement_version = 1;
        registration.retirement_ranks = vec![u32::from(index)];
    }
    if matches!(role, Role::SealableRetirementReady(_) | Role::SessionPrefill(_) | Role::SessionPrefillOldLayout(_)) {
        registration
            .request_types
            .push(ts_wire::frames::REQUEST_ADMISSION_SEAL.into());
    }
    if matches!(role, Role::SessionPrefill(_) | Role::SessionPrefillOldLayout(_)) {
        registration.request_types.push("request_admission_session_add_v1".into());
    }
    if matches!(role, Role::SessionPrefillOldLayout(_)) {
        registration.positional_layouts.0.iter_mut()
            .find(|(name, _)| name == "TokenizedGenerateReqInput").unwrap().1
            .retain(|field| field != "admission_session");
    }
    input
        .send(single(encode_frames(&registration)))
        .await
        .unwrap();
    let mut output = PushSocket::new();
    output.connect(&init.addresses.outputs[0]).await.unwrap();

    let mut running: HashSet<String> = HashSet::new();
    loop {
        let frames = tokio::select! {
            message = input.recv() => message.unwrap().into_vec(),
            Some(frames) = push.recv() => {
                output.send(single(frames)).await.unwrap();
                continue;
            }
            reason = kill.recv() => {
                if let Some(Some(cause)) = reason {
                    input.send(ZmqMessage::from(Bytes::from_static(cause.frame()))).await.unwrap();
                    continue;
                }
                output.send(single(EngineOutput::Dead.to_frames())).await.unwrap();
                return;
            }
        };
        let request = EngineRequest::from_frames(&frames).unwrap();
        if let EngineRequest::TryAdd(attempt) = &request {
            let Some(StrOrList::One(rid)) = &attempt.request.rid else {
                panic!("admission without a rid");
            };
            admission_nonces
                .lock()
                .unwrap()
                .insert(rid.clone(), attempt.attempt_nonce.clone());
        }
        let _ = received.send(request.clone());
        match request {
            // Admission replies and tokens are explicitly driven by each test.
            EngineRequest::TryAdd(_) | EngineRequest::SealAdmission(_) => {}
            EngineRequest::Add(request) => {
                let Some(StrOrList::One(rid)) = request.rid else {
                    panic!("request without a rid");
                };
                let prompt = request.input_ids.map_or(0, |ids| ids.len() as i64);
                let steps = request.sampling_params.max_new_tokens;
                running.insert(rid.clone());
                if request.ready_generation.is_some() {
                    continue;
                }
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
                    output
                        .send(single(EngineOutput::Batch(Box::new(batch)).to_frames()))
                        .await
                        .unwrap();
                }
            }
            EngineRequest::Abort(rids) => {
                for rid in rids {
                    if running.remove(&rid) {
                        let batch = step(index, &rid, 2, Some("abort"), 0, &running, false);
                        output
                            .send(single(EngineOutput::Batch(Box::new(batch)).to_frames()))
                            .await
                            .unwrap();
                    }
                }
            }
            // A flush succeeds on engine 0 only; nothing else is paused.
            EngineRequest::Control(request) => {
                let reply = match *request {
                    ControlRequest::Drain(_) => {
                        if matches!(
                            role,
                            Role::Ready(_)
                                | Role::RetirementReady(_)
                                | Role::SealableRetirementReady(_)
                        ) {
                            // A test can hold the acknowledgement while other
                            // control broadcasts must still reach every engine.
                            continue;
                        }
                        ControlOutput::Drain(ts_wire::control::DrainReqOutput {
                            rid: None,
                            http_worker_ipc: None,
                            success: true,
                            message: String::new(),
                        })
                    }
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
            EngineRequest::Call(_)
            | EngineRequest::Encode(_)
            | EngineRequest::ReadyCancel(_)
            | EngineRequest::ReadyPause(_)
            | EngineRequest::ExecutorAccepted(_) => {}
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
) -> BatchTokenIDOutSlim {
    let token = 1000 * i32::from(index) + k as i32;
    BatchTokenIDOutSlim {
        rids: Some(vec![rid.to_owned()]),
        output_ids: vec![if finish == Some("abort") {
            vec![]
        } else {
            vec![token]
        }],
        finished_reasons: vec![finish.unwrap_or("").to_owned()],
        prompt_tokens: vec![prompt],
        completion_tokens: vec![k],
        cached_tokens: vec![0],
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
        ready_outputs: Vec::new(),
        ready_load: None,
        finish_reason_details: vec![None],
        spec_verify_ct: vec![],
        accept_draft_tokens: vec![],
        input_token_logprobs_val: vec![],
        input_token_logprobs_idx: vec![],
        input_top_logprobs_val: vec![],
        input_top_logprobs_idx: vec![],
        output_top_logprobs_val: vec![],
        output_top_logprobs_idx: vec![],
        reasoning_tokens: vec![k * 10],
    }
}
