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

//! External CPU fixture for cross-project Ready closure tests. Only the GPU and
//! peer network are substituted; native scheduling, sealing and census are real.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "bounded external engine fixture; launch explicitly with handshake/stop paths"]
fn serve_native_admission_sessions() {
    serve(Role::Decode);
}

#[test]
#[ignore = "bounded external prefill fixture; launch explicitly with handshake/stop paths"]
fn serve_native_prefill_owner() {
    serve(Role::Prefill);
}

fn prefill_worker() -> Worker {
    let (mut listeners, addresses) = mesh_listeners(1);
    prefill_worker_on(0, listeners.pop().unwrap(), &addresses)
}

fn prefill_worker_on(rank: usize, listener: Listener, addresses: &[String]) -> Worker {
    prefill_worker_with_native_preparation(rank, listener, addresses, None)
}

fn prefill_worker_with_native_preparation(
    rank: usize,
    listener: Listener,
    addresses: &[String],
    prepared_rid: Option<&str>,
) -> Worker {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        ..Wire::default()
    }));
    let setup = Setup {
        pd: Some(Pd {
            role: Role::Prefill,
            wire: wire.clone(),
        }),
        ..Setup::default()
    };
    let ranks = Ranks {
        mesh: Mesh::connect(rank, listener, addresses, Duration::from_secs(5)).unwrap(),
        replica: Group::new(1, (0..addresses.len()).collect(), rank).unwrap(),
        pp: None,
        dp: None,
        ep: None,
    };
    let mut scheduler = new_scheduler(Tiers::DeviceOnly, Role::Prefill, 1, &setup);
    if let Some(rid) = prepared_rid {
        // Reproduce a partially installed replica using the real C++ allocator.
        // This rank owns a slot while the other rank has no request at all.
        scheduler
            .submit_requests(&[ts_scheduler::RequestSpec {
                request_id: rid.into(),
                admission_id: 91,
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: Vec::new(),
                peer_holder: String::new(),
                tokens: vec![1, 2, 3, 4],
                max_new_tokens: 4,
                max_cached_prefix_tokens: i32::MAX,
                imported_ready: false,
            }])
            .unwrap();
        // Ordinary P first enters Bootstrapping; only the real bootstrap
        // completion makes its first chunk eligible for physical allocation.
        scheduler.next_execution_plan(false, false);
        scheduler
            .advance(&[ts_scheduler::ForwardEvent {
                kind: ts_scheduler::ForwardEventKind::PdBootstrapped,
                request_id: rid.into(),
                tokens: Vec::new(),
                spec_candidate_ids: Vec::new(),
                reserve_num_tokens: 0,
                bootstrap_token: -1,
            }])
            .unwrap();
        let _plan = scheduler.next_execution_plan(false, false);
        assert_eq!(scheduler.sizes().allocated_request_slots, 1);
    }
    EventLoop::new(
        Arc::new(parking_lot::Mutex::new(scheduler)),
        fake_device(Layout::Single, 0, &setup),
        Adapter::default(),
        OutputProcessor::new(
            None,
            1,
            None,
            Role::Prefill,
            FinishLog {
                enabled: false,
                request_stats: false,
                ttft_percentage: 0,
            },
            false,
            None,
        ),
        loop_config(0, false, &setup),
        ranks,
        Subsystems {
            admission_sessions: Some(
                ts_control::admission_session::SessionBook::new(64, 1 << 20, 20_000).unwrap(),
            ),
            transfer: Some(Box::new(FakePeer {
                role: Role::Prefill,
                rank: 0,
                wire,
                deferred: false,
                tracked: Vec::new(),
                ready: None,
            })),
            ..Subsystems::default()
        },
    )
}

/// Test-only delivery barrier after the real native proof has been computed.
/// It never changes the proof, pauses the scheduler, or synthesizes an owner.
struct ProofGate<T> {
    root: std::path::PathBuf,
    held: Option<T>,
    released: bool,
}

impl<T: serde::Serialize> ProofGate<T> {
    fn configured(name: &str) -> Option<Self> {
        let root = match std::env::var(name) {
            Ok(root) => std::path::PathBuf::from(root),
            Err(std::env::VarError::NotPresent) => return None,
            Err(error) => panic!("invalid test proof gate: {error}"),
        };
        assert!(
            root.is_dir() && !root.join("held.json").exists() && !root.join("release").exists()
        );
        Some(Self {
            root,
            held: None,
            released: false,
        })
    }

    fn forward(&mut self, mut replies: Vec<T>) -> Vec<T> {
        if self.released {
            return replies;
        }
        if !replies.is_empty() {
            assert_eq!(replies.len(), 1, "one request per proof-gated fixture");
            assert!(self.held.is_none(), "a native proof was already held");
            let proof = replies.pop().unwrap();
            let bytes = serde_json::to_vec(&proof).unwrap();
            std::fs::write(self.root.join("held.tmp"), &bytes).unwrap();
            std::fs::rename(self.root.join("held.tmp"), self.root.join("held.json")).unwrap();
            self.held = Some(proof);
        }
        if self.root.join("release").exists() {
            let proof = self
                .held
                .take()
                .expect("release must follow the actual held-proof event");
            std::fs::write(
                self.root.join("forwarded.json"),
                serde_json::to_vec(&proof).unwrap(),
            )
            .unwrap();
            self.released = true;
            return vec![proof];
        }
        Vec::new()
    }
}

fn serve(role: Role) {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_ansi(false)
        .try_init()
        .expect("fresh external native fixture tracing subscriber");
    let handshake =
        std::env::var("TS_NATIVE_BRIDGE_HANDSHAKE").expect("explicit handshake address");
    let stop = std::path::PathBuf::from(
        std::env::var("TS_NATIVE_BRIDGE_STOP").expect("explicit owned stop path"),
    );
    assert!(!stop.exists());
    let network = Arc::new(Mutex::new(Network::default()));
    network.lock().unwrap().deployment.insert(1, vec![1]);
    let mut worker = match role {
        Role::Decode => worker(1, 1, network, &[], 100),
        Role::Prefill => prefill_worker(),
        Role::Plain => panic!("this fixture requires an explicit P or Ready D role"),
    };
    let (observer, ranks) = worker.retirement_registration().unwrap();
    let mut ready = EngineCoreReadyResponse {
        max_model_len: 4096,
        world_size: 1,
        data_parallel_size: 1,
        data_parallel_rank: 0,
        retirement_version: 1,
        instance_id: observer.clone(),
        retirement_instance_id: observer,
        retirement_ranks: ranks,
        ..Default::default()
    };
    ready.declare_scheduler();
    ready.request_types.push("request_retirement_v1".into());
    ready.request_types.extend(
        [
            "request_admission_seal_v1",
            "request_admission_session_add_v1",
        ]
        .map(str::to_owned),
    );
    if role == Role::Decode {
        ready.request_types.push("decode_ready_control_v3".into());
        ready.request_types.extend(
            [
                ts_wire::frames::REQUEST_TRY_ADD,
                ts_wire::frames::REQUEST_READY_CANCEL,
                ts_wire::frames::REQUEST_EXECUTOR_ACCEPTED,
            ]
            .map(str::to_owned),
        );
    }
    let mut transport =
        EngineTransport::connect(&handshake, 0, ready, Duration::from_secs(10)).unwrap();
    let mut seal_gate =
        ProofGate::<ts_wire::AdmissionSealReply>::configured("TS_NATIVE_BRIDGE_PREFILL_SEAL_GATE");
    let mut retired_gate =
        ProofGate::<ts_wire::RequestRetired>::configured("TS_NATIVE_BRIDGE_DECODE_RETIRED_GATE");
    assert!(seal_gate.is_none() || role == Role::Prefill);
    assert!(retired_gate.is_none() || role == Role::Decode);
    let until = Instant::now() + Duration::from_secs(30);
    while !stop.exists() && !transport.closed() {
        assert!(
            Instant::now() < until,
            "external native CPU fixture exceeded its 30-second bound"
        );
        let messages = transport.receive(Some(Duration::from_millis(1)));
        worker.frontend_mut().messages.extend(messages);
        worker.round(false).unwrap();
        let front = worker.frontend_mut();
        for reply in std::mem::take(&mut front.admissions) {
            transport.admission(reply);
        }
        let replies = std::mem::take(&mut front.admission_seals);
        let replies = match &mut seal_gate {
            Some(gate) => gate.forward(replies),
            None => replies,
        };
        for reply in replies {
            transport.admission_sealed(reply);
        }
        let receipts = std::mem::take(&mut front.retired);
        let receipts = match &mut retired_gate {
            Some(gate) => gate.forward(receipts),
            None => receipts,
        };
        for receipt in receipts {
            transport.retired(receipt);
        }
        for notice in std::mem::take(&mut front.notices) {
            transport.ready(notice);
        }
        for reply in std::mem::take(&mut front.controls) {
            transport.reply(reply);
        }
        transport.send(std::mem::take(&mut front.output), front.last_load.clone());
    }
    assert!(
        stop.exists(),
        "the caller must explicitly close this owned fixture"
    );
}

#[test]
fn ordinary_prefill_refusal_seals_all_replica_ranks_and_blocks_late_add() {
    let (listeners, addresses) = mesh_listeners(2);
    let workers: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, listener)| {
            let addresses = addresses.clone();
            thread::spawn(move || {
                let mut worker = prefill_worker_on(rank, listener, &addresses);
                let mut late_inputs = VecDeque::new();
                if rank == 0 {
                    let mut input = disaggregated("p-refused-two-ranks", 900, 8, 4);
                    input.ready_generation = None;
                    input.ready_reply_route = None;
                    input.ready_deadline_unix_ms = None;
                    input.return_logprob = true; // Real ingress capability refusal before admission.
                    input.retirement_nonce = Some("p-two-ranks:prefill".into());
                    let session = ts_wire::RequestAdmissionSession {
                        rid: "p-refused-two-ranks".into(),
                        request_generation: 73,
                        retirement_nonce: "p-two-ranks:prefill".into(),
                        deadline_unix_ms: u64::try_from(
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_millis(),
                        )
                        .unwrap()
                            + 10_000,
                    };
                    input.admission_session = Some(session.clone());
                    let mut late = input.clone();
                    late.return_logprob = false;
                    let mut stripped = late.clone();
                    stripped.admission_session = None;
                    stripped.retirement_nonce = None;
                    worker.frontend_mut().messages.extend([
                        EngineRequest::Add(Box::new(input)),
                        EngineRequest::SealAdmission(Box::new(ts_wire::AdmissionSealRequest {
                            seal_id: "p-seal".into(),
                            session,
                        })),
                    ]);
                    late_inputs.extend([
                        EngineRequest::Add(Box::new(late)),
                        EngineRequest::Add(Box::new(stripped)),
                    ]);
                }
                worker.round(false).unwrap();
                // Use later native rounds so ordinary same-batch duplicate suppression
                // cannot substitute for the retained session's actual closure check.
                for _ in 0..2 {
                    if let Some(input) = late_inputs.pop_front() {
                        worker.frontend_mut().messages.push(input);
                    }
                    worker.round(false).unwrap();
                }
                let frontend = worker.frontend_mut();
                assert!(frontend
                    .admissions
                    .iter()
                    .all(|reply| reply.status != "accepted"));
                (frontend.admission_seals.clone(), frontend.output.clone())
            })
        })
        .collect();
    let outcomes: Vec<_> = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect();
    assert!(outcomes[1].0.is_empty());
    let reply = &outcomes[0].0[0];
    assert!(reply.error.is_none());
    assert!(reply.native_admission_id.is_none());
    let proof = reply
        .not_submitted
        .as_ref()
        .expect("all-rank ordinary P closure");
    assert_eq!(proof.replica_ranks, vec![0, 1]);
    assert!(proof.remaining.is_zero());
    assert_eq!(outcomes[0].1.len(), 3);
    assert!(outcomes[0]
        .1
        .iter()
        .all(|output| output.finish_reason.is_some()));
}

#[test]
fn ordinary_prefill_seal_remains_available_while_paused_or_draining() {
    for operation in [
        pause("keep"),
        pause("abort"),
        ControlRequest::Drain(ts_wire::control::DrainReqInput {
            rid: None,
            http_worker_ipc: None,
        }),
    ] {
        let (listeners, addresses) = mesh_listeners(2);
        let workers: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let addresses = addresses.clone();
                let operation = operation.clone();
                thread::spawn(move || {
                    let mut worker = prefill_worker_on(rank, listener, &addresses);
                    if rank == 0 {
                        worker
                            .frontend_mut()
                            .messages
                            .push(EngineRequest::Control(Box::new(operation)));
                    }
                    worker.round(false).unwrap();
                    if rank == 0 {
                        worker
                            .frontend_mut()
                            .messages
                            .push(EngineRequest::SealAdmission(Box::new(
                                ts_wire::AdmissionSealRequest {
                                    seal_id: "p-paused-seal".into(),
                                    session: ts_wire::RequestAdmissionSession {
                                        rid: "p-unsubmitted-paused".into(),
                                        request_generation: 101,
                                        retirement_nonce: "p-paused:prefill".into(),
                                        deadline_unix_ms: u64::try_from(
                                            std::time::SystemTime::now()
                                                .duration_since(std::time::UNIX_EPOCH)
                                                .unwrap()
                                                .as_millis(),
                                        )
                                        .unwrap()
                                            + 10_000,
                                    },
                                },
                            )));
                    }
                    worker.round(false).unwrap();
                    worker.frontend_mut().admission_seals.clone()
                })
            })
            .collect();
        let outcomes: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();
        assert!(outcomes[1].is_empty());
        assert_eq!(outcomes[0].len(), 1);
        let proof = outcomes[0][0]
            .not_submitted
            .as_ref()
            .expect("seal must remain available to both ordinary P ranks");
        assert_eq!(proof.replica_ranks, vec![0, 1]);
        assert!(proof.remaining.is_zero());
    }
}

#[test]
fn ordinary_prefill_seal_rejects_one_rank_with_an_actual_native_slot() {
    let (listeners, addresses) = mesh_listeners(2);
    let workers: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, listener)| {
            let addresses = addresses.clone();
            thread::spawn(move || {
                let mut worker = prefill_worker_with_native_preparation(
                    rank,
                    listener,
                    &addresses,
                    if rank == 1 {
                        Some("p-partial-native-owner")
                    } else {
                        None
                    },
                );
                if rank == 0 {
                    worker.frontend_mut().messages.extend([
                        EngineRequest::Control(Box::new(pause("keep"))),
                        EngineRequest::SealAdmission(Box::new(ts_wire::AdmissionSealRequest {
                            seal_id: "p-partial-seal".into(),
                            session: ts_wire::RequestAdmissionSession {
                                rid: "p-partial-native-owner".into(),
                                request_generation: 102,
                                retirement_nonce: "p-partial:prefill".into(),
                                deadline_unix_ms: u64::try_from(
                                    std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)
                                        .unwrap()
                                        .as_millis(),
                                )
                                .unwrap()
                                    + 10_000,
                            },
                        })),
                    ]);
                }
                worker.round(false).unwrap();
                worker.frontend_mut().admission_seals.clone()
            })
        })
        .collect();
    let outcomes: Vec<_> = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect();
    assert!(outcomes[1].is_empty());
    assert_eq!(outcomes[0].len(), 1);
    let reply = &outcomes[0][0];
    assert!(reply.not_submitted.is_none());
    assert!(reply.native_admission_id.is_none());
    assert!(reply.error.as_deref().unwrap().contains("members disagree"));
}
