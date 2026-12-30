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

//! Health checks over the engine's native control transport.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use tokio::runtime::Runtime;
use ts_control::{event_loop::Frontend, health::Health, transport::EngineTransport};
use ts_wire::{
    control::{CheckHealthReqInput, CheckHealthReqOutput, ControlCall, ControlReplySlim},
    encode_frames, ControlOutput, ControlRequest, EngineCoreReadyResponse, EngineOutput,
    EngineRequest, HandshakeAddresses, HandshakeInitMessage, StrOrList, Value,
};
use zeromq::{PullSocket, RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

const ENGINE_INDEX: u16 = 7;
const WIRE_TIMEOUT: Duration = Duration::from_secs(5);

fn ipc() -> String {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("tsh-{}-{id}.sock", std::process::id()));
    format!("ipc://{}", path.display())
}

struct WirePeer {
    input: RouterSocket,
    output: PullSocket,
    engine_identity: Bytes,
    runtime: Runtime,
}

impl WirePeer {
    fn connect(
        connect_engine: impl FnOnce(&str) -> EngineTransport + Send + 'static,
    ) -> (Self, EngineTransport) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (input, output, engine_identity, engine) = runtime.block_on(async {
            let mut handshake = RouterSocket::new();
            let handshake_address = ipc();
            handshake.bind(&handshake_address).await.unwrap();
            let mut input = RouterSocket::new();
            let input_address = ipc();
            input.bind(&input_address).await.unwrap();
            let mut output = PullSocket::new();
            let output_address = ipc();
            output.bind(&output_address).await.unwrap();

            let engine = thread::spawn(move || connect_engine(&handshake_address));
            tokio::time::timeout(WIRE_TIMEOUT, async {
                let hello = handshake.recv().await.unwrap().into_vec();
                let init = HandshakeInitMessage {
                    addresses: HandshakeAddresses {
                        inputs: vec![input_address],
                        outputs: vec![output_address],
                        ..Default::default()
                    },
                    parallel_config: Default::default(),
                };
                let mut init_frames = vec![hello[0].clone()];
                init_frames.extend(encode_frames(&init));
                handshake
                    .send(ZmqMessage::try_from(init_frames).unwrap())
                    .await
                    .unwrap();
                handshake.recv().await.unwrap();
                let ready = input.recv().await.unwrap().into_vec();
                (input, output, ready[0].clone(), engine)
            })
            .await
            .expect("the engine registered over ZMQ")
        });
        let transport = engine.join().unwrap();
        (
            Self {
                input,
                output,
                engine_identity,
                runtime,
            },
            transport,
        )
    }

    fn send(&mut self, request: EngineRequest) {
        let mut frames = vec![self.engine_identity.clone()];
        frames.extend(request.to_frames());
        self.runtime.block_on(async {
            self.input
                .send(ZmqMessage::try_from(frames).unwrap())
                .await
                .unwrap();
        });
    }

    fn receive(&mut self) -> EngineOutput {
        self.runtime.block_on(async {
            let reply = tokio::time::timeout(WIRE_TIMEOUT, self.output.recv())
                .await
                .expect("the engine answered without polling the control loop")
                .unwrap()
                .into_vec();
            EngineOutput::from_frames(&reply).unwrap()
        })
    }

    fn request(&mut self, request: EngineRequest) -> EngineOutput {
        let mut frames = vec![self.engine_identity.clone()];
        frames.extend(request.to_frames());
        self.runtime.block_on(async {
            tokio::time::timeout(WIRE_TIMEOUT, async {
                self.input
                    .send(ZmqMessage::try_from(frames).unwrap())
                    .await
                    .unwrap();
                let reply = self.output.recv().await.unwrap().into_vec();
                EngineOutput::from_frames(&reply).unwrap()
            })
            .await
            .expect("the engine answered without polling the control loop")
        })
    }

    fn check_health(&mut self, call_id: i64, args: Vec<Value>) -> ControlReplySlim {
        let reply = self.request(EngineRequest::Call(Box::new(ControlCall {
            call_id,
            method: "check_health".to_owned(),
            args,
        })));
        let EngineOutput::ControlReply(reply) = reply else {
            panic!("expected a call reply, got {reply:?}");
        };
        assert_eq!(reply.call_id, call_id);
        assert_eq!(reply.engine_index, i64::from(ENGINE_INDEX));
        reply
    }

    fn check_health_typed(&mut self) -> CheckHealthReqOutput {
        let rid = Some(StrOrList::One("health-query".to_owned()));
        let http_worker_ipc = Some("origin".to_owned());
        let reply = self.request(EngineRequest::Control(Box::new(
            ControlRequest::CheckHealth(CheckHealthReqInput {
                rid: rid.clone(),
                http_worker_ipc: http_worker_ipc.clone(),
            }),
        )));
        let EngineOutput::Control(reply) = reply else {
            panic!("expected a typed control reply, got {reply:?}");
        };
        let ControlOutput::CheckHealth(reply) = *reply else {
            panic!("expected a typed health reply, got {reply:?}");
        };
        assert_eq!(reply.rid, rid);
        assert_eq!(reply.http_worker_ipc, http_worker_ipc);
        reply
    }
}

fn ready() -> EngineCoreReadyResponse {
    let mut ready = EngineCoreReadyResponse::default();
    ready.declare_scheduler();
    ready
}

fn connect_with_health(health: Arc<Health>) -> (WirePeer, EngineTransport) {
    WirePeer::connect(move |handshake| {
        EngineTransport::connect_with_health(handshake, ENGINE_INDEX, ready(), WIRE_TIMEOUT, health)
            .unwrap()
    })
}

#[test]
fn health_call_without_a_snapshot_answers_false_while_the_loop_is_blocked() {
    let (mut wire, _transport) = WirePeer::connect(|handshake| {
        EngineTransport::connect(handshake, ENGINE_INDEX, ready(), WIRE_TIMEOUT).unwrap()
    });
    let reply = wire.check_health(101, Vec::new());
    assert!(!reply.success);
    assert_eq!(reply.message, None);
    assert!(!wire.check_health_typed().success);
}

#[test]
fn native_and_typed_health_report_progress_without_polling_or_renewing_it() {
    let timeout = Duration::from_secs(45);
    let now = Instant::now();
    let health = Arc::new(Health::new(timeout, now));
    let (mut wire, mut transport) = connect_with_health(Arc::clone(&health));

    let starting = health.snapshot();
    assert!(!wire.check_health(201, Vec::new()).success);
    assert!(!wire.check_health_typed().success);
    assert_eq!(health.snapshot(), starting);

    let epoch = health.mark_serving(Instant::now());
    health.record_business_success(epoch, Instant::now());
    let serving = health.snapshot();
    assert!(wire.check_health(202, Vec::new()).success);
    assert!(wire.check_health_typed().success);
    assert_eq!(health.snapshot(), serving);
    assert!(transport.receive(None).is_empty());
}

#[test]
fn native_and_typed_health_report_stalled_work_despite_a_fresh_control_heartbeat() {
    // Keep the control heartbeat fresh, but give pending business work an
    // already expired start time so the test does not sleep out the timeout.
    let timeout = Duration::from_secs(45);
    let started = Instant::now() - timeout;
    let health = Arc::new(Health::new(timeout, started));
    health.mark_serving(started);
    health.observe_work(started, true);
    let (mut wire, _transport) = connect_with_health(Arc::clone(&health));
    health.heartbeat(Instant::now());
    let stalled = health.snapshot();
    assert!(!wire.check_health(203, Vec::new()).success);
    assert!(!wire.check_health_typed().success);
    assert_eq!(health.snapshot(), stalled);
}

#[test]
fn native_health_rejects_arguments_even_when_the_engine_is_healthy() {
    let now = Instant::now();
    let health = Arc::new(Health::new(Duration::from_secs(45), now));
    let epoch = health.mark_serving(now);
    health.record_business_success(epoch, now);
    let (mut wire, _transport) = connect_with_health(health);
    let reply = wire.check_health(301, vec![Value::Bool(true)]);
    assert!(!reply.success);
    assert!(reply.message.is_some());
    assert!(wire.check_health(302, Vec::new()).success);
}

#[test]
fn pending_native_health_does_not_block_business_input() {
    let now = Instant::now();
    let health = Arc::new(Health::new(WIRE_TIMEOUT, now));
    health.mark_serving(now);
    let (mut wire, mut transport) = connect_with_health(health.clone());
    wire.send(EngineRequest::Call(Box::new(ControlCall {
        call_id: 401,
        method: "check_health".to_owned(),
        args: Vec::new(),
    })));
    wire.send(EngineRequest::Abort(vec!["business".to_owned()]));
    let messages = transport.receive(Some(WIRE_TIMEOUT));
    assert!(matches!(messages.as_slice(), [EngineRequest::Abort(rids)] if rids == &["business"]));
    let intent = (0..100)
        .find_map(|_| {
            let intent = health.claim_probe();
            if intent.is_none() {
                thread::sleep(Duration::from_millis(1));
            }
            intent
        })
        .expect("idle health request published an intent");
    health.retire_probe(intent, true);
    let EngineOutput::ControlReply(reply) = wire.receive() else {
        panic!("expected health reply");
    };
    assert_eq!(reply.call_id, 401);
    assert!(reply.success);
    assert_eq!(health.snapshot().last_business_success, None);
}

#[test]
fn native_and_typed_idle_checks_join_the_same_probe() {
    let now = Instant::now();
    let health = Arc::new(Health::new(WIRE_TIMEOUT, now));
    health.mark_serving(now);
    let (mut wire, mut transport) = connect_with_health(health.clone());
    wire.send(EngineRequest::Call(Box::new(ControlCall {
        call_id: 402,
        method: "check_health".to_owned(),
        args: Vec::new(),
    })));
    wire.send(EngineRequest::Control(Box::new(
        ControlRequest::CheckHealth(CheckHealthReqInput {
            rid: Some(StrOrList::One("shared-health".to_owned())),
            http_worker_ipc: Some("origin".to_owned()),
        }),
    )));
    let intent = (0..100)
        .find_map(|_| {
            let intent = health.claim_probe();
            if intent.is_none() {
                thread::sleep(Duration::from_millis(1));
            }
            intent
        })
        .expect("an idle native check published a probe");
    // The business round-trip proves the native input task consumed both health
    // requests before we complete their shared probe.
    wire.send(EngineRequest::Abort(Vec::new()));
    assert!(
        matches!(transport.receive(Some(WIRE_TIMEOUT)).as_slice(), [EngineRequest::Abort(rids)] if rids.is_empty())
    );
    thread::sleep(Duration::from_millis(10));
    assert!(health.claim_probe().is_none());
    health.note_probe_compute_finished(intent);
    health.retire_probe(intent, true);
    let mut native = false;
    let mut typed = false;
    for _ in 0..2 {
        match wire.receive() {
            EngineOutput::ControlReply(reply) => {
                assert_eq!(reply.call_id, 402);
                assert!(reply.success);
                native = true;
            }
            EngineOutput::Control(reply) => {
                let ControlOutput::CheckHealth(reply) = *reply else {
                    panic!("expected typed health");
                };
                assert_eq!(reply.rid, Some(StrOrList::One("shared-health".to_owned())));
                assert_eq!(reply.http_worker_ipc.as_deref(), Some("origin"));
                assert!(reply.success);
                typed = true;
            }
            other => panic!("unexpected output {other:?}"),
        }
    }
    assert!(native && typed);
    assert_eq!(health.snapshot().last_business_success, None);
}
