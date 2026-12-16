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

//! Two independent event loops with real native schedulers. Only the GPU and
//! inter-host transport use stand-ins. Every peer message arrives twice.

use super::*;
use ts_control::ready::{Coordinator, Settings};
use ts_pd::ready::{
    ControlMessageIdentity, ControlOperationIdentity, HandoffId, ReadyShard, ReadyTransport,
    WriteReceipt,
};
use ts_wire::{ReadyClaim, ReadyNotice};

type ReleaseLog = Arc<Mutex<Vec<(String, i32)>>>;

const REQUEST_TIMEOUT_MS: u64 = 30_000;

#[derive(Default)]
struct Network {
    sent_identities: Vec<ControlMessageIdentity>,
    inboxes: HashMap<u16, Vec<Vec<u8>>>,
    bootstrap_tokens: HashMap<u64, i32>,
    deployment: std::collections::BTreeMap<u16, Vec<u16>>,
    local_preference_ms: u64,
    max_pending_requests: Option<usize>,
    writes: Vec<HandoffId>,
    landings: HashMap<u16, Arc<Mutex<Vec<Landing>>>>,
    releases: HashMap<u16, ReleaseLog>,
    wires: HashMap<u16, Arc<Mutex<Wire>>>,
    control_poll_delay: HashMap<u16, Duration>,
    release_gate: Option<Arc<Gate>>,
    release_waiting: Option<Arc<AtomicUsize>>,
    release_completed: Option<Arc<AtomicUsize>>,
    execution_started: Option<Arc<AtomicUsize>>,
    plans: HashMap<u16, Arc<Mutex<Vec<ExecutedPlan>>>>,
    retired_sender: Option<std::sync::mpsc::Sender<ts_wire::RequestRetired>>,
    hold_writes: bool,
    uncertain_write: bool,
    drop_first_accept: bool,
    fail_first_fence: bool,
    // Network writer exhaustion is injected only by the production gate tests.
    reject_writer_capacity: bool,
    write_attempts: Vec<HandoffId>,
    imports_started: Vec<HandoffId>,
}

pub(super) struct Peer {
    port: u16,
    wire: Arc<Mutex<Wire>>,
    network: Arc<Mutex<Network>>,
    imports: HashMap<String, HandoffId>,
    receipts: Vec<WriteReceipt>,
    quarantined: Vec<WriteReceipt>,
    writers: Arc<ts_pd::ready::WriteCapacity>,
    write_permits: HashMap<HandoffId, ts_pd::ready::WritePermit>,
}

impl Peer {
    fn shard(&self, rid: &str, claim: Option<HandoffId>) -> ReadyShard {
        ReadyShard {
            rid: rid.to_owned(),
            destination: claim.is_some(),
            claim,
            nonce_address: 32,
            signature: [0; 32],
            version: 1,
            allocation_id: format!("{}-{rid}", self.port),
            cache_id: self.port.to_string(),
            session_id: self.port.to_string(),
            tp_rank: 0,
            tp_size: 1,
            arena_base: 32,
            layout: String::new(),
            manifest: String::new(),
        }
    }
}

impl ReadyTransport for Peer {
    fn control_pending(&self, _: &str, _: u16) -> bool {
        false
    }
    fn send_control_tracked(
        &self,
        host: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<ts_pd::ready::ControlSendTicket, String> {
        self.send_control(host, port, payload, identity)?;
        Ok(ts_pd::ready::ControlSendTicket::local_completed())
    }
    fn track_landing(&mut self, _: &str) -> Result<(), String> {
        Ok(())
    }
    fn begin_import(&mut self, id: &HandoffId) -> Result<(), String> {
        self.network
            .lock()
            .unwrap()
            .imports_started
            .push(id.clone());
        self.imports.insert(id.rid.clone(), id.clone());
        Ok(())
    }
    fn take_import_slots(&mut self) -> Vec<(String, i32, ReadyShard)> {
        let slots = self.wire.lock().unwrap().slots.clone();
        let allocated: Vec<_> = self
            .imports
            .iter()
            .filter_map(|(rid, id)| {
                Some((
                    rid.clone(),
                    *slots.get(rid)?,
                    self.shard(rid, Some(id.clone())),
                ))
            })
            .collect();
        for (rid, _, _) in &allocated {
            self.imports.remove(rid);
        }
        allocated
    }
    fn landed_shard(&self, rid: &str) -> Option<ReadyShard> {
        Some(self.shard(rid, None))
    }
    fn forget_ready(&mut self, rid: &str) {
        self.imports.remove(rid);
    }
    fn request_retirement_pending(&self, rid: &str) -> bool {
        self.imports.contains_key(rid)
            || self.write_permits.keys().any(|id| id.rid == rid)
            || self
                .receipts
                .iter()
                .chain(&self.quarantined)
                .any(|receipt| receipt.operation.rid == rid)
    }
    fn validate_shards(
        &self,
        source: &ReadyShard,
        destination: &ReadyShard,
        id: &HandoffId,
    ) -> Result<u64, String> {
        if destination.claim.as_ref() == Some(id) && source.rid == id.rid {
            Ok(64)
        } else {
            Err("wrong reservation".into())
        }
    }
    fn write_capacity(&self) -> (usize, usize) {
        self.writers.status()
    }
    fn reserve_write(&mut self, id: &HandoffId) -> Result<ts_pd::ready::WritePermit, String> {
        let mut network = self.network.lock().unwrap();
        network.write_attempts.push(id.clone());
        if network.reject_writer_capacity {
            return Err("Decode Ready writer limit".into());
        }
        self.writers.reserve(id)
    }
    fn start_reserved_write(
        &mut self,
        permit: ts_pd::ready::WritePermit,
        id: HandoffId,
        from: ReadyShard,
        to: ReadyShard,
        limit: u64,
    ) -> Result<(), String> {
        let active = self.receipts.iter().map(|write| write.bytes).sum::<u64>();
        if self.validate_shards(&from, &to, &id)? > limit.saturating_sub(active) {
            return Err("concurrent write budget exceeded".into());
        }
        let mut network = self.network.lock().unwrap();
        self.write_permits.insert(id.clone(), permit);
        network.writes.push(id.clone());
        self.receipts.push(WriteReceipt {
            operation: id,
            tp_rank: 0,
            bytes: 64,
            retired: true,
            result: Ok(()),
        });
        Ok(())
    }
    fn poll_writes(&mut self) -> Vec<WriteReceipt> {
        let network = self.network.lock().unwrap();
        if network.hold_writes {
            return Vec::new();
        }
        let mut receipts = std::mem::take(&mut self.receipts);
        if !network.uncertain_write {
            for mut receipt in self.quarantined.drain(..) {
                receipt.retired = true;
                receipts.push(receipt);
            }
        }
        if network.uncertain_write {
            for receipt in &mut receipts {
                receipt.retired = false;
                receipt.result = Err("native write retirement unknown".into());
            }
        }
        for receipt in &receipts {
            if receipt.retired {
                self.write_permits.remove(&receipt.operation);
            } else {
                self.quarantined.push(receipt.clone());
            }
        }
        receipts
    }
    fn control_address(&self) -> (String, u16) {
        ("worker".into(), self.port)
    }
    fn send_control(
        &self,
        _: &str,
        port: u16,
        payload: Vec<u8>,
        identity: ControlMessageIdentity,
    ) -> Result<(), String> {
        let mut net = self.network.lock().unwrap();
        if net.drop_first_accept
            && serde_json::from_slice::<serde_json::Value>(&payload).unwrap()["message"]
                .get("Accepted")
                .is_some()
        {
            net.drop_first_accept = false;
            return Err("peer temporarily unavailable".into());
        }
        net.sent_identities.push(identity);
        let inbox = net.inboxes.entry(port).or_default();
        inbox.push(payload.clone());
        inbox.push(payload);
        Ok(())
    }
    fn poll_control(&mut self) -> Vec<Vec<u8>> {
        let delay = self
            .network
            .lock()
            .unwrap()
            .control_poll_delay
            .remove(&self.port);
        if let Some(delay) = delay {
            thread::sleep(delay);
        }
        self.network
            .lock()
            .unwrap()
            .inboxes
            .remove(&self.port)
            .unwrap_or_default()
    }
}

#[derive(Default)]
struct Adapter {
    last_load: Load,
    messages: Vec<EngineRequest>,
    notices: Vec<ReadyNotice>,
    output: Vec<StreamedOutput>,
    controls: Vec<ControlOutput>,
    admissions: Vec<ts_wire::AdmissionReply>,
    admission_seals: Vec<ts_wire::AdmissionSealReply>,
    retired: Vec<ts_wire::RequestRetired>,
    retired_sender: Option<std::sync::mpsc::Sender<ts_wire::RequestRetired>>,
}
impl Frontend for Adapter {
    fn retired(&mut self, receipt: ts_wire::RequestRetired) {
        if let Some(sender) = &self.retired_sender {
            let _ = sender.send(receipt.clone());
        }
        self.retired.push(receipt);
    }
    fn admission_sealed(&mut self, reply: ts_wire::AdmissionSealReply) {
        self.admission_seals.push(reply);
    }
    fn admission(&mut self, reply: ts_wire::AdmissionReply) {
        self.admissions.push(reply);
    }

    fn closed(&self) -> bool {
        false
    }
    fn receive(&mut self, _: Option<Duration>) -> Vec<EngineRequest> {
        std::mem::take(&mut self.messages)
    }
    fn ready(&mut self, notice: ReadyNotice) {
        if notice
            .migration
            .as_ref()
            .is_some_and(|m| m.stages.iter().any(|s| s.stage == "Completed"))
        {
            assert!(
                self.output.iter().any(|row| {
                    row.finish_reason.is_some()
                        && row.ready_output.as_ref().and_then(|id| id.claim.as_ref())
                            == Some(&notice.claim)
                }),
                "the result route observed success before the final token batch"
            );
        }
        self.notices.push(notice);
    }
    fn send(&mut self, mut outputs: Vec<StreamedOutput>, load: Load) {
        self.last_load = load;
        self.output.append(&mut outputs);
    }
    fn reply(&mut self, output: ControlOutput) {
        self.controls.push(output);
    }
}
type Worker = EventLoop<FakeDevice, Adapter>;

fn worker(
    port: u16,
    peer: u16,
    network: Arc<Mutex<Network>>,
    rooms: &[u64],
    idle_timeout_s: u64,
) -> Worker {
    worker_with_grammars(port, peer, network, rooms, idle_timeout_s, None)
}

fn worker_with_grammars(
    port: u16,
    peer: u16,
    network: Arc<Mutex<Network>>,
    rooms: &[u64],
    idle_timeout_s: u64,
    grammars: Option<Grammars>,
) -> Worker {
    let (mut listeners, addresses) = mesh_listeners(1);
    let ranks = Ranks {
        mesh: Mesh::connect(
            0,
            listeners.pop().unwrap(),
            &addresses,
            Duration::from_secs(1),
        )
        .unwrap(),
        replica: Group::new(1, vec![0], 0).unwrap(),
        pp: None,
        dp: None,
        ep: None,
    };
    worker_on_mesh(port, peer, network, rooms, idle_timeout_s, ranks, grammars).0
}

fn worker_on_mesh(
    port: u16,
    peer: u16,
    network: Arc<Mutex<Network>>,
    rooms: &[u64],
    idle_timeout_s: u64,
    mut ranks: Ranks,
    grammars: Option<Grammars>,
) -> (Worker, Arc<Mutex<usize>>) {
    let wire = Arc::new(Mutex::new(Wire {
        prefill_ranks: 1,
        fail_next_fence: network.lock().unwrap().fail_first_fence,
        ..Wire::default()
    }));
    network.lock().unwrap().wires.insert(port, wire.clone());
    for room in rooms {
        wire.lock().unwrap().rooms.insert(
            *room,
            WireRoom {
                sent: Some(
                    network
                        .lock()
                        .unwrap()
                        .bootstrap_tokens
                        .get(room)
                        .copied()
                        .unwrap_or(1000),
                ),
                sent_by: vec![0],
                ..WireRoom::default()
            },
        );
    }
    let (release_gate, release_waiting, release_completed, execution_started) = {
        let net = network.lock().unwrap();
        (
            net.release_gate.clone(),
            net.release_waiting.clone(),
            net.release_completed.clone(),
            net.execution_started.clone(),
        )
    };
    let setup = Setup {
        release_gate_rank: Some(0),
        release_gate,
        release_waiting,
        release_completed,
        execution_started,
        decode_ready: true,
        grammar: grammars.is_some(),
        resident_requests: Some(16),
        pd: Some(Pd {
            role: Role::Decode,
            wire: wire.clone(),
        }),
        ..Setup::default()
    };
    let scheduler = Arc::new(parking_lot::Mutex::new(new_scheduler(
        Tiers::DeviceOnly,
        Role::Decode,
        1,
        &setup,
    )));
    let device = fake_device(Layout::Single, 0, &setup);
    let idle_forwards = device.idle_forwards.clone();
    network
        .lock()
        .unwrap()
        .plans
        .insert(port, device.plans.clone());
    network
        .lock()
        .unwrap()
        .landings
        .insert(port, device.landed.clone());
    network
        .lock()
        .unwrap()
        .releases
        .insert(port, device.released.clone());
    let address = |port| ("worker".to_owned(), port);
    let (peers, local_peers, local_preference_ms, max_pending_requests) = {
        let net = network.lock().unwrap();
        if let Some(siblings) = net.deployment.get(&port) {
            (
                net.deployment.keys().copied().map(address).collect(),
                siblings.iter().copied().map(address).collect(),
                net.local_preference_ms,
                net.max_pending_requests.unwrap_or(64),
            )
        } else {
            (
                vec![address(port), address(peer)],
                vec![address(port)],
                0,
                net.max_pending_requests.unwrap_or(64),
            )
        }
    };
    let ready = Coordinator::start(
        Settings {
            instance_id: port.to_string(),
            compatibility_id: "greedy-kv-v1".into(),
            peers,
            local_peers,
            local_preference_ms,
            execution_slots: 8,
            resident_slots: 16,
            idle_timeout_s,
            max_transfer_bytes: 1024,
            max_write_tasks: 16,
            max_pending_requests,
            max_pending_bytes: 1 << 20,
            max_admission_sessions: 128,
            max_admission_session_bytes: 1 << 20,
            max_output_messages: 64,
            request_timeout_ms: REQUEST_TIMEOUT_MS,
        },
        &mut ranks,
        Some(("worker".into(), port)),
    )
    .unwrap();
    let mut adapter = Adapter {
        retired_sender: network.lock().unwrap().retired_sender.clone(),
        ..Adapter::default()
    };
    for room in rooms {
        let mut req = disaggregated(
            &format!("r{room}"),
            *room,
            8,
            if *room == 100 { 1 } else { 4 },
        );
        req.sampling_params.temperature = 0.0;
        req.ready_generation = Some(1);
        req.ready_deadline_unix_ms = Some(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64
                + 20_000,
        );
        req.ready_reply_route = Some(format!("route-{room}"));
        adapter.messages.push(EngineRequest::Add(Box::new(req)));
    }
    let transfer = FakePeer {
        role: Role::Decode,
        rank: 0,
        wire: wire.clone(),
        deferred: false,
        tracked: Vec::new(),
        ready: Some(Peer {
            port,
            wire,
            network,
            imports: HashMap::new(),
            receipts: Vec::new(),
            quarantined: Vec::new(),
            writers: ts_pd::ready::WriteCapacity::new(16),
            write_permits: HashMap::new(),
        }),
    };
    let worker = EventLoop::new(
        scheduler,
        device,
        adapter,
        OutputProcessor::new(
            None,
            1,
            None,
            Role::Decode,
            false,
            RequestLogConfig {
                is_reporting_rank: false,
                include_finish_stats: false,
            },
            false,
            None,
        ),
        loop_config(0, false, &setup),
        ranks,
        Subsystems {
            ready: Some(ready),
            admission_sessions: Some(
                ts_control::admission_session::SessionBook::new(128, 1 << 20, REQUEST_TIMEOUT_MS)
                    .unwrap(),
            ),
            grammars,
            transfer: Some(Box::new(transfer)),
            ..Subsystems::default()
        },
    );
    (worker, idle_forwards)
}

#[test]
fn a_ready_handoff_between_dp_replicas_keeps_the_idle_ep_rank_in_step() {
    let network = Arc::new(Mutex::new(Network::default()));
    let (listeners, addresses) = mesh_listeners(2);
    let confirmed: Arc<Mutex<Option<ReadyClaim>>> = Arc::default();
    let workers: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, listener)| {
            let addresses = addresses.clone();
            let network = network.clone();
            let confirmed = confirmed.clone();
            std::thread::spawn(move || {
                let ranks = Ranks {
                    mesh: Mesh::connect(rank, listener, &addresses, Duration::from_secs(5))
                        .unwrap(),
                    replica: Group::new(1, vec![rank], rank).unwrap(),
                    pp: None,
                    dp: Some(Group::new(0, vec![0, 1], rank).unwrap()),
                    ep: Some(Group::new(3, vec![0, 1], rank).unwrap()),
                };
                let source = rank == 0;
                let rooms: Vec<u64> = if source { (1..=9).collect() } else { vec![100] };
                let (mut worker, idle) = worker_on_mesh(
                    if source { 1 } else { 2 },
                    if source { 2 } else { 1 },
                    network,
                    &rooms,
                    100,
                    ranks,
                    None,
                );
                // First let the source fill its eight local reservations. Activate the
                // target afterwards so its first probe sees a published ninth row.
                let mut first_probe = if source {
                    Vec::new()
                } else {
                    std::mem::take(&mut worker.frontend_mut().messages)
                };
                let mut accepted = false;
                for step in 0..100 {
                    if step == 25 {
                        worker.frontend_mut().messages.append(&mut first_probe);
                    }
                    worker.round(false).unwrap();
                    let adapter = worker.frontend_mut();
                    let mut claim = confirmed.lock().unwrap();
                    if source {
                        if let Some(notice) = adapter.notices.iter().find(|notice| {
                            notice.kind == "ClaimConfirmed" && notice.claim.executor_id == "2"
                        }) {
                            *claim = Some(notice.claim.clone());
                        }
                    } else if !accepted {
                        if let Some(authorized) = claim.as_ref().filter(|c| {
                            adapter
                                .notices
                                .iter()
                                .any(|notice| notice.kind == "ExecutorHello" && notice.claim == **c)
                        }) {
                            adapter
                                .messages
                                .push(EngineRequest::ExecutorAccepted(Box::new(
                                    authorized.clone(),
                                )));
                            accepted = true;
                        }
                    }
                    drop(claim);
                    std::thread::sleep(Duration::from_millis(1));
                }
                let adapter = std::mem::take(worker.frontend_mut());
                let idle = *idle.lock().unwrap();
                (adapter, idle)
            })
        })
        .collect();
    let [(source, idle), (target, _)]: [_; 2] = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .unwrap();
    let claim = confirmed
        .lock()
        .unwrap()
        .clone()
        .expect("the target claimed the source's ninth Ready request");
    let tokens: Vec<_> = target
        .output
        .iter()
        .filter(|row| row.rid == claim.rid)
        .flat_map(|row| &row.output_ids)
        .copied()
        .collect();
    assert_eq!(tokens, [1001, 1002, 1003]);
    assert!(source.output.iter().all(|row| row.rid != claim.rid));
    assert!(source
        .notices
        .iter()
        .any(|notice| notice.kind == "LandingReleased" && notice.claim == claim));
    assert!(
        idle >= tokens.len(),
        "the idle EP peer joins each imported decode forward"
    );
}

fn prepare() -> (Worker, Worker, Arc<Mutex<Network>>, ReadyClaim) {
    prepare_before(None)
}

fn prepare_before(timeout: Option<Duration>) -> (Worker, Worker, Arc<Mutex<Network>>, ReadyClaim) {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    if let Some(timeout) = timeout {
        let deadline = (std::time::SystemTime::now() + timeout)
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        for message in &mut source.frontend_mut().messages {
            if let EngineRequest::Add(req) = message {
                req.ready_deadline_unix_ms = Some(deadline);
            }
        }
    }
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    assert_eq!(
        source
            .frontend_mut()
            .notices
            .iter()
            .filter(|n| n.kind == "ExecutorHello")
            .count(),
        8
    );
    for _ in 0..100 {
        target.round(false).unwrap();
        source.round(false).unwrap();
        if !network.lock().unwrap().writes.is_empty() {
            break;
        }
    }
    assert_eq!(
        network.lock().unwrap().writes.len(),
        1,
        "duplicate Claim submitted more than one write"
    );
    let confirm = source
        .frontend_mut()
        .notices
        .iter()
        .find(|n| n.kind == "ClaimConfirmed" && n.claim.executor_id == "2")
        .unwrap()
        .claim
        .clone();
    assert!(
        target.frontend_mut().notices.is_empty(),
        "an in-flight write authorized the executor"
    );
    (source, target, network, confirm)
}

fn stages(worker: &mut Worker, claim: &ReadyClaim) -> Vec<ts_wire::ReadyMigrationStage> {
    worker
        .frontend_mut()
        .notices
        .iter()
        .filter(|n| &n.claim == claim)
        .flat_map(|n| {
            let Some(migration) = &n.migration else {
                return Vec::new();
            };
            assert_eq!(migration.version, 1);
            assert!(migration.stages.iter().all(|s| s.is_valid_for(claim)));
            migration.stages.clone()
        })
        .collect()
}

#[test]
fn a_remote_landing_executes_once_after_frontend_acceptance() {
    let (mut source, mut target, network, claim) = prepare();
    network.lock().unwrap().hold_writes = false;
    for _ in 0..8 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert_eq!(
        target
            .frontend_mut()
            .notices
            .iter()
            .find(|n| n.kind == "ExecutorHello")
            .unwrap()
            .claim,
        claim
    );
    let mut stale_cancel = claim.clone();
    stale_cancel.reservation_id += 1;
    target.frontend_mut().messages.extend([
        EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: claim.rid.clone(),
            request_generation: claim.request_generation,
            claim: Some(stale_cancel),
        })),
        EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: claim.rid.clone(),
            request_generation: claim.request_generation + 1,
            claim: Some(claim.clone()),
        })),
        EngineRequest::Abort(vec![claim.rid.clone()]),
    ]);
    let mut stale = claim.clone();
    stale.reservation_id += 1;
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(stale)));
    for _ in 0..4 {
        target.round(false).unwrap();
    }
    assert!(!target
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == claim.rid));
    for _ in 0..2 {
        target
            .frontend_mut()
            .messages
            .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
    }
    for _ in 0..16 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    let tokens: Vec<_> = target
        .frontend_mut()
        .output
        .iter()
        .filter(|o| o.rid == claim.rid)
        .flat_map(|o| o.output_ids.clone())
        .collect();
    assert_eq!(tokens, [1001, 1002, 1003]);
    let source_stages = stages(&mut source, &claim);
    assert_eq!(
        source_stages.iter().map(|s| s.version).collect::<Vec<_>>(),
        [1, 4]
    );
    let target_stages = stages(&mut target, &claim);
    assert_eq!(
        target_stages.iter().map(|s| s.version).collect::<Vec<_>>(),
        [2, 3, 6]
    );
    assert_eq!(target_stages[2].outcome.as_deref(), Some("success"));
    assert!(source
        .frontend_mut()
        .notices
        .iter()
        .filter(|n| n.claim.executor_id == n.claim.landing_id)
        .all(|n| n.migration.is_none()));
    assert!(source
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "LandingReleased" && n.claim == claim));
    assert!(!source
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == claim.rid));
}

#[test]
fn cancelling_during_a_write_waits_for_retirement_and_rejects_late_acceptance() {
    let (mut source, mut target, network, claim) = prepare();
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: claim.rid.clone(),
            request_generation: claim.request_generation,
            claim: None,
        })));
    for _ in 0..3 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert!(!source
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "LandingReleased" || n.kind == "Failed"));
    network.lock().unwrap().hold_writes = false;
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
    for _ in 0..10 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert!(source
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "Failed" && n.claim == claim));
    assert!(!target
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ExecutorHello"));
    let source_stages = stages(&mut source, &claim);
    assert_eq!(
        source_stages.iter().map(|s| s.version).collect::<Vec<_>>(),
        [1, 5, 4]
    );
    assert_eq!(source_stages[1].outcome.as_deref(), Some("cancelled"));
    assert_eq!(source_stages[1].failure_stage.as_deref(), Some("Transfer"));
    assert!(stages(&mut target, &claim).is_empty());
    assert!(!target
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == claim.rid));
}

#[test]
fn pausing_pulls_keeps_local_requests_live_and_resuming_accepts_new_peer_work() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyPause(true));
    for _ in 0..20 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert!(network.lock().unwrap().writes.is_empty());
    assert!(target
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == "r100" && row.finish_reason.is_some()));
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyPause(false));
    for _ in 0..80 {
        target.round(false).unwrap();
        source.round(false).unwrap();
        if !network.lock().unwrap().writes.is_empty() {
            break;
        }
    }
    assert_eq!(network.lock().unwrap().writes.len(), 1);
}

#[test]
fn graceful_stop_holds_the_frontend_until_the_last_accepted_decode_finishes() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &[1], 100);
    // The configured endpoint must remain live to acknowledge source shutdown.
    let mut target = worker(2, 1, network, &[], 100);
    for _ in 0..12 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let claim = source
        .frontend_mut()
        .notices
        .iter()
        .find(|n| n.kind == "ExecutorHello")
        .unwrap()
        .claim
        .clone();
    assert!(
        !source.round(true).unwrap(),
        "still awaiting frontend acceptance"
    );
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
    assert!((0..16).any(|_| {
        target.round(false).unwrap();
        source.round(false).unwrap()
    }));
    assert!(source
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == claim.rid && row.finish_reason.is_some()));
}

#[test]
fn a_stale_query_after_prefill_idle_cannot_start_an_import() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100, 101], 1);
    let next = target.frontend_mut().messages.pop().unwrap();
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    // Deliver the first query, but keep its reply in the target's input
    // queue until the timer makes the old activity epoch expire.
    for _ in 0..10 {
        target.round(false).unwrap();
    }
    source.round(false).unwrap();
    std::thread::sleep(Duration::from_millis(1100));
    for _ in 0..10 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    assert!(network.lock().unwrap().writes.is_empty());
    target.frontend_mut().messages.push(next);
    for _ in 0..100 {
        target.round(false).unwrap();
        source.round(false).unwrap();
        if !network.lock().unwrap().writes.is_empty() {
            break;
        }
    }
    assert_eq!(network.lock().unwrap().writes.len(), 1);
}

#[test]
fn an_accepted_executor_retries_source_retirement_after_final_output() {
    let (mut source, mut target, network, claim) = prepare();
    network.lock().unwrap().hold_writes = false;
    for _ in 0..8 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    network.lock().unwrap().drop_first_accept = true;
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
    for _ in 0..16 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    assert!(target
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == claim.rid && row.finish_reason.is_some()));
    let released = |source: &mut Worker| {
        source
            .frontend_mut()
            .notices
            .iter()
            .filter(|notice| notice.kind == "LandingReleased" && notice.claim == claim)
            .count()
    };
    assert_eq!(released(&mut source), 0);
    assert_eq!(
        stages(&mut target, &claim).last().unwrap().stage,
        "Completed"
    );
    assert_eq!(
        stages(&mut source, &claim).last().unwrap().stage,
        "ClaimConfirmed"
    );
    std::thread::sleep(Duration::from_millis(300));
    for _ in 0..6 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    assert_eq!(released(&mut source), 1);
    assert_eq!(network.lock().unwrap().writes.len(), 1);
}

#[test]
fn a_failed_landing_fence_quarantines_only_one_admission() {
    let network = Arc::new(Mutex::new(Network {
        fail_first_fence: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network, &[1, 2], 100);
    for _ in 0..16 {
        source.round(false).unwrap();
    }
    let hello: Vec<_> = source
        .frontend_mut()
        .notices
        .iter()
        .filter(|notice| notice.kind == "ExecutorHello")
        .collect();
    assert_eq!(hello.len(), 1);
    let live = hello[0].claim.clone();
    let errors: Vec<_> = source
        .frontend_mut()
        .output
        .iter()
        .filter(|row| row.finish_reason.is_some())
        .collect();
    assert_eq!(errors.len(), 1);
    assert_ne!(errors[0].rid, live.rid);
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(live.clone())));
    for _ in 0..16 {
        source.round(false).unwrap();
    }
    assert!(source
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == live.rid && row.finish_reason.is_some()));
}

#[test]
fn overlapping_writes_share_the_configured_transfer_budget() {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=10).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    let until = std::time::Instant::now() + Duration::from_secs(3);
    while network.lock().unwrap().writes.len() < 2 && std::time::Instant::now() < until {
        target.round(false).unwrap();
        source.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(network.lock().unwrap().writes.len(), 2);
}

#[test]
fn accepted_executor_reports_cancellation_after_the_source_has_retired() {
    let (mut source, mut target, network, claim) = prepare();
    network.lock().unwrap().hold_writes = false;
    for _ in 0..8 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
    target.round(false).unwrap();
    source.round(false).unwrap();
    assert_eq!(
        stages(&mut source, &claim).last().unwrap().stage,
        "LandingReleased"
    );
    drop(source);
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: claim.rid.clone(),
            request_generation: claim.request_generation,
            claim: Some(claim.clone()),
        })));
    for _ in 0..12 {
        target.round(false).unwrap();
    }
    let observed = stages(&mut target, &claim);
    assert_eq!(
        observed.iter().map(|s| s.version).collect::<Vec<_>>(),
        [2, 3, 6]
    );
    assert_eq!(observed[2].outcome.as_deref(), Some("cancelled"));
    assert_eq!(observed[2].failure_stage.as_deref(), Some("Decode"));
}

#[test]
fn a_quarantined_write_reports_failure_without_claiming_source_release() {
    let (mut source, mut target, network, claim) = prepare();
    {
        let mut network = network.lock().unwrap();
        network.hold_writes = false;
        network.uncertain_write = true;
    }
    for _ in 0..10 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let observed = stages(&mut source, &claim);
    assert_eq!(
        observed.iter().map(|s| s.version).collect::<Vec<_>>(),
        [1, 5]
    );
    assert_eq!(observed[1].outcome.as_deref(), Some("failed"));
    assert_eq!(observed[1].failure_stage.as_deref(), Some("Transfer"));
    assert!(stages(&mut target, &claim).is_empty());
}

#[test]
fn remote_preparation_and_landing_retirement_do_not_count_as_decode_execution() {
    let (mut source, mut target, network, claim) = prepare();
    let landing = source.frontend_mut().last_load;
    let preparing = target.frontend_mut().last_load;
    assert_eq!(landing.ready_counts.landing_cleanup, 1);
    assert_eq!(preparing.ready_counts.import_preparing, 1);
    assert_eq!((landing.num_running, preparing.num_running), (0, 0));
    assert_eq!(
        (
            landing.ready_counts.executor_owned,
            preparing.ready_counts.executor_owned
        ),
        (0, 0)
    );
    network.lock().unwrap().hold_writes = false;
    for _ in 0..8 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    // Target import is complete but its execution binding is still pending.
    assert_eq!(source.frontend_mut().last_load.num_running, 0);
    assert_eq!(target.frontend_mut().last_load.num_running, 0);
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim)));
    let mut saw_decoding = false;
    for _ in 0..16 {
        target.round(false).unwrap();
        let executing = target.frontend_mut().last_load;
        if executing.num_running == 1 {
            assert_eq!(executing.ready_counts.executor_owned, 1);
            assert_eq!(executing.ready_counts.import_preparing, 0);
            saw_decoding = true;
        }
        source.round(false).unwrap();
        assert_eq!(source.frontend_mut().last_load.num_running, 0);
    }
    assert!(saw_decoding);
    assert_eq!(
        source.frontend_mut().last_load.ready_counts.landing_cleanup,
        0
    );
    assert_eq!(
        target.frontend_mut().last_load.ready_counts.executor_owned,
        0
    );
}

// D1 offers its ninth landed request while seven long generations hold
// D2's physical permits. Two later local arrivals can contend for the last permit.
fn last_slot_pull() -> (Worker, Worker, Arc<Mutex<Network>>, Vec<EngineRequest>) {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &(100..=109).collect::<Vec<_>>(), 100);
    let mut late = target.frontend_mut().messages.split_off(8);
    for message in &mut target.frontend_mut().messages[1..] {
        if let EngineRequest::Add(input) = message {
            input.sampling_params.max_new_tokens = Some(128);
        }
    }
    if let EngineRequest::Add(input) = &mut late[0] {
        input.sampling_params.max_new_tokens = Some(24);
    }
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    for _ in 0..15 {
        target.round(false).unwrap();
    }
    let accepts: Vec<_> = target
        .frontend_mut()
        .notices
        .iter()
        .filter(|n| n.kind == "ExecutorHello")
        .map(|n| EngineRequest::ExecutorAccepted(Box::new(n.claim.clone())))
        .collect();
    assert_eq!(accepts.len(), 7);
    target.frontend_mut().messages.extend(accepts);
    let until = std::time::Instant::now() + Duration::from_secs(2);
    while std::time::Instant::now() < until {
        target.round(false).unwrap();
        source.round(false).unwrap();
        if network
            .lock()
            .unwrap()
            .inboxes
            .get(&2)
            .is_some_and(|inbox| {
                inbox.iter().any(|msg| {
                    serde_json::from_slice::<serde_json::Value>(msg).unwrap()["message"]
                        .get("Description")
                        .is_some()
                })
            })
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(target.frontend_mut().last_load.num_running, 7);
    (source, target, network, late)
}

#[test]
fn local_claim_and_peer_description_share_the_last_slot_budget() {
    let (mut source, mut target, network, mut late) = last_slot_pull();
    let pending = network.lock().unwrap().inboxes.remove(&2).unwrap();
    assert!(pending.iter().any(|msg| {
        serde_json::from_slice::<serde_json::Value>(msg).unwrap()["message"]
            .get("Description")
            .is_some()
    }));
    let landings = network.lock().unwrap().landings[&2].clone();
    let prior = landings.lock().unwrap().len();
    target.frontend_mut().messages.push(late.remove(0));
    for _ in 0..15 {
        target.round(false).unwrap();
        if landings.lock().unwrap().len() > prior {
            break;
        }
    }
    assert_eq!(landings.lock().unwrap().len(), prior + 1);
    target.round(false).unwrap(); // All shards fenced. The scheduler publishes the candidate.
    assert!(!target
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.claim.rid == "r108"));
    network.lock().unwrap().inboxes.insert(2, pending);
    target.round(false).unwrap(); // A real Description and the new local Ready in one round.
    assert!(target
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ClaimConfirmed" && n.claim.rid == "r108"));
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    for _ in 0..15 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert!(network.lock().unwrap().writes.is_empty());
}

#[test]
fn local_ready_executes_during_a_committed_peer_write_and_peer_still_finishes() {
    let (mut source, mut target, network, mut late) = last_slot_pull();
    for _ in 0..20 {
        target.round(false).unwrap();
        source.round(false).unwrap();
        if !network.lock().unwrap().writes.is_empty() {
            break;
        }
    }
    assert_eq!(network.lock().unwrap().writes.len(), 1);
    target.frontend_mut().messages.push(late.remove(0));
    for _ in 0..12 {
        target.round(false).unwrap();
    }
    let local = target
        .frontend_mut()
        .notices
        .iter()
        .find(|n| n.kind == "ExecutorHello" && n.claim.rid == "r108")
        .expect("local Ready can use the available decode slot during DMA")
        .claim
        .clone();
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(local)));
    for _ in 0..4 {
        target.round(false).unwrap();
    }
    assert_eq!(target.frontend_mut().last_load.num_running, 8);
    assert!(target
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == "r108" && o.finish_reason.is_none()));
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    network.lock().unwrap().hold_writes = false;
    for _ in 0..12 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let remote = target
        .frontend_mut()
        .notices
        .iter()
        .find(|n| n.kind == "ExecutorHello" && n.claim.landing_id == "1")
        .unwrap()
        .claim
        .clone();
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(remote.clone())));
    target.frontend_mut().messages.push(late.remove(0));
    for _ in 0..48 {
        source.round(false).unwrap();
        target.round(false).unwrap();
        if target
            .frontend_mut()
            .notices
            .iter()
            .any(|n| n.kind == "ExecutorHello" && n.claim.rid == "r109")
        {
            // The already accepted import obtained the next released permit.
            assert!(target
                .frontend_mut()
                .output
                .iter()
                .any(|o| o.rid == remote.rid));
            break;
        }
    }
    assert!(target
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ExecutorHello" && n.claim.rid == "r109"));
    assert!(target
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == remote.rid && o.finish_reason.is_some()));
    assert_eq!(network.lock().unwrap().writes.len(), 1);
}

#[test]
fn a_write_with_no_receipt_reports_deadline_before_either_grant_is_released() {
    let timeout = Duration::from_secs(1);
    let (mut source, mut target, network, claim) = prepare_before(Some(timeout));
    std::thread::sleep(timeout);
    for _ in 0..6 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let observed = stages(&mut source, &claim);
    assert_eq!(
        observed.iter().map(|s| s.version).collect::<Vec<_>>(),
        [1, 5]
    );
    assert_eq!(observed[1].outcome.as_deref(), Some("deadline_exceeded"));
    assert_eq!(
        source.frontend_mut().last_load.ready_counts.landing_cleanup,
        1
    );
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    assert!(stages(&mut target, &claim).is_empty());
    network.lock().unwrap().hold_writes = false;
    for _ in 0..8 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let versions: Vec<_> = stages(&mut source, &claim)
        .iter()
        .map(|s| s.version)
        .collect();
    assert_eq!(versions, [1, 5, 4]);
    assert_eq!(
        source.frontend_mut().last_load.ready_counts.landing_cleanup,
        0
    );
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    assert!(!target
        .frontend_mut()
        .output
        .iter()
        .any(|o| o.rid == claim.rid));
}

fn has_peer_message(network: &Network, recipient: u16, sender: u16, kind: &str) -> bool {
    network
        .inboxes
        .get(&recipient)
        .into_iter()
        .flatten()
        .any(|raw| {
            let message: serde_json::Value = serde_json::from_slice(raw).unwrap();
            message["sender"]["address"][1] == sender && message["message"].get(kind).is_some()
        })
}

// Both real consumers have an active query. Deliver their probes together on
// the first round each surplus candidate is seen, irrespective of wall-clock
// delays between rounds on a loaded host.
fn competing_deployments() -> (Worker, Worker, Worker, Arc<Mutex<Network>>, Vec<u8>) {
    let network = Arc::new(Mutex::new(Network {
        deployment: [(1, vec![1, 2]), (2, vec![1, 2]), (3, vec![3])].into(),
        local_preference_ms: 20,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut sibling = worker(2, 1, network.clone(), &[100], 100);
    let mut external = worker(3, 1, network.clone(), &[100], 100);
    for _ in 0..10 {
        external.round(false).unwrap();
        sibling.round(false).unwrap();
    }
    let probes = network.lock().unwrap().inboxes.remove(&1).unwrap();
    let probe = |sender: u16| {
        probes
            .iter()
            .find(|raw| {
                let value: serde_json::Value = serde_json::from_slice(raw).unwrap();
                value["sender"]["address"][1] == sender && value["message"].get("Probe").is_some()
            })
            .unwrap()
            .clone()
    };
    let external_probe = probe(3);
    let sibling_probe = probe(2);
    for _ in 0..20 {
        network
            .lock()
            .unwrap()
            .inboxes
            .insert(1, vec![external_probe.clone(), sibling_probe.clone()]);
        source.round(false).unwrap();
        if has_peer_message(&network.lock().unwrap(), 2, 1, "Available") {
            break;
        }
    }
    assert!(has_peer_message(
        &network.lock().unwrap(),
        2,
        1,
        "Available"
    ));
    assert!(!has_peer_message(
        &network.lock().unwrap(),
        3,
        1,
        "Available"
    ));
    (source, sibling, external, network, external_probe)
}

#[test]
fn a_sibling_replica_wins_the_initial_offer_and_transfers_its_own_kv() {
    let (mut source, mut sibling, _external, network, _) = competing_deployments();
    for _ in 0..20 {
        sibling.round(false).unwrap();
        source.round(false).unwrap();
    }
    let writes = network.lock().unwrap().writes.clone();
    assert_eq!(writes.len(), 1);
    assert_eq!(
        (
            writes[0].landing_id.as_str(),
            writes[0].executor_id.as_str()
        ),
        ("1", "2")
    );
    assert!(sibling
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ExecutorHello" && n.claim.rid == writes[0].rid));
}

#[test]
fn repeated_external_probes_do_not_extend_the_sibling_offer_window() {
    let (mut source, _sibling, mut external, network, probe) = competing_deployments();
    let start = std::time::Instant::now();
    while start.elapsed() < Duration::from_secs(1) {
        network
            .lock()
            .unwrap()
            .inboxes
            .entry(1)
            .or_default()
            .push(probe.clone());
        source.round(false).unwrap();
        if has_peer_message(&network.lock().unwrap(), 3, 1, "Available") {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(has_peer_message(
        &network.lock().unwrap(),
        3,
        1,
        "Available"
    ));
    for _ in 0..20 {
        external.round(false).unwrap();
        source.round(false).unwrap();
    }
    let writes = network.lock().unwrap().writes.clone();
    assert_eq!(writes.len(), 1);
    assert_eq!(
        (
            writes[0].landing_id.as_str(),
            writes[0].executor_id.as_str()
        ),
        ("1", "3")
    );
    assert!(external
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ExecutorHello" && n.claim.rid == writes[0].rid));
}

// Production validation ownership: validate_ts_failure_gates owns this tail
// and Network's writer-capacity injection. See tests/READY_FAILURE_GATES.md.

#[test]
fn production_gate_writer_capacity_is_reserved_before_exclusive_claim() {
    let network = Arc::new(Mutex::new(Network {
        reject_writer_capacity: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while network.lock().unwrap().write_attempts.is_empty() && std::time::Instant::now() < deadline
    {
        target.round(false).unwrap();
        source.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    let attempts = network.lock().unwrap().write_attempts.clone();
    assert!(network.lock().unwrap().writes.is_empty());
    for _ in 0..20 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    let remote: Vec<_> = source
        .frontend_mut()
        .notices
        .iter()
        .filter(|notice| notice.claim.executor_id == "2")
        .cloned()
        .collect();
    let claimed = remote.iter().any(|notice| notice.kind == "ClaimConfirmed");
    let observations: Vec<_> = remote
        .iter()
        .flat_map(|notice| {
            notice
                .migration
                .iter()
                .flat_map(|migration| &migration.stages)
        })
        .map(|stage| stage.stage.as_str())
        .collect();
    eprintln!(
        "writer exhaustion: attempts={}, submitted writes=0, exclusive claim={claimed}, stages={observations:?}",
        attempts.len()
    );
    // A capacity refusal is temporary. Once the transport has capacity, the
    // still-Ready request must be claimable, without a new client attempt.
    network.lock().unwrap().reject_writer_capacity = false;
    let retry_deadline = std::time::Instant::now() + Duration::from_secs(3);
    while network.lock().unwrap().writes.is_empty() && std::time::Instant::now() < retry_deadline {
        target.round(false).unwrap();
        source.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    let resumed = network.lock().unwrap().writes.len();
    eprintln!("writer capacity restored: writes for the original attempt={resumed}");
    assert!(
        !claimed,
        "writer capacity was checked after the irreversible native claim; stages={observations:?}"
    );
    assert_eq!(
        resumed, 1,
        "temporary writer pressure must leave Ready work retryable"
    );
}

fn unknown_dma_worker_pair() -> (
    Worker,
    Worker,
    Arc<Mutex<Network>>,
    EngineRequest,
    ReadyClaim,
) {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=10).collect::<Vec<_>>(), 100);
    let late = source.frontend_mut().messages.pop().unwrap();
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while network.lock().unwrap().writes.is_empty() && std::time::Instant::now() < deadline {
        target.round(false).unwrap();
        source.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(network.lock().unwrap().writes.len(), 1);
    let claim = source
        .frontend_mut()
        .notices
        .iter()
        .find(|notice| notice.kind == "ClaimConfirmed" && notice.claim.executor_id == "2")
        .unwrap()
        .claim
        .clone();
    {
        let mut net = network.lock().unwrap();
        net.hold_writes = false;
        net.uncertain_write = true;
    }
    for _ in 0..12 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let observed = stages(&mut source, &claim);
    assert_eq!(
        observed
            .iter()
            .map(|stage| stage.version)
            .collect::<Vec<_>>(),
        [1, 5]
    );
    assert_eq!(observed[1].outcome.as_deref(), Some("failed"));
    (source, target, network, late, claim)
}

#[test]
fn production_gate_unknown_dma_stops_new_bootstrap_in_the_event_loop() {
    let (mut source, mut target, network, late, claim) = unknown_dma_worker_pair();
    let landings = network.lock().unwrap().landings[&1].clone();
    let before = landings.lock().unwrap().len();
    source.frontend_mut().messages.push(late.clone());
    for _ in 0..20 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let after = landings.lock().unwrap().len();
    eprintln!(
        "unknown DMA retirement: failed claim={}, source landings before={before}, after fresh Bootstrap={after}",
        claim.rid
    );
    assert_eq!(
        after, before,
        "the EventLoop admitted a fresh P-to-D landing after an unfenced native DMA"
    );
    // Only a later retired receipt may reopen admission. Merely waiting above
    // did not release the grant or the writer reservation.
    network.lock().unwrap().uncertain_write = false;
    for _ in 0..20 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    source.frontend_mut().messages.push(late);
    for _ in 0..20 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    assert_eq!(
        landings.lock().unwrap().len(),
        before + 1,
        "confirmed retirement must reopen Bootstrap admission"
    );
}

#[test]
fn production_gate_pending_dma_drain_allows_profile_stop_only() {
    use ts_wire::control::{DrainReqInput, PROFILE_STOP};
    let (mut source, mut target, network, late, _) = unknown_dma_worker_pair();
    let profile = |kind| {
        EngineRequest::Control(Box::new(ControlRequest::Profile(ProfileReq {
            rid: None,
            http_worker_ipc: None,
            kind,
            output_dir: None,
            start_step: None,
            num_steps: None,
            activities: None,
            profile_by_stage: false,
            with_stack: None,
            record_shapes: None,
            profile_id: None,
        })))
    };
    source.frontend_mut().messages.push(profile(PROFILE_START));
    source.round(false).unwrap();
    assert!(
        matches!(source.frontend_mut().controls.last(), Some(ControlOutput::Profile(r)) if r.success)
    );
    let landings = network.lock().unwrap().landings[&1].clone();
    let before = landings.lock().unwrap().len();
    source.frontend_mut().messages.extend([
        EngineRequest::Control(Box::new(ControlRequest::Drain(DrainReqInput {
            rid: None,
            http_worker_ipc: None,
        }))),
        profile(PROFILE_STOP),
        profile(PROFILE_START),
        profile(99),
        EngineRequest::Control(Box::new(pause("abort"))),
        EngineRequest::Control(Box::new(ControlRequest::ReleaseMemoryOccupation(
            ReleaseMemoryOccupationReqInput {
                transition_id: None,
                rid: None,
                http_worker_ipc: None,
                tags: Some(vec!["kv_cache".into()]),
            },
        ))),
        late,
    ]);
    for _ in 0..20 {
        source.round(false).unwrap();
        target.round(false).unwrap();
    }
    let frontend = source.frontend_mut();
    let profiles: Vec<_> = frontend
        .controls
        .iter()
        .filter_map(|reply| match reply {
            ControlOutput::Profile(r) => Some((r.success, r.message.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        profiles.iter().map(|r| r.0).collect::<Vec<_>>(),
        [true, true, false, false],
        "{profiles:?}"
    );
    assert!(
        !frontend
            .controls
            .iter()
            .any(|r| matches!(r, ControlOutput::Drain(_))),
        "unknown DMA must keep Drain pending"
    );
    assert!(frontend
        .controls
        .iter()
        .any(|r| matches!(r, ControlOutput::PauseScheduler(r) if !r.success)));
    assert!(frontend
        .controls
        .iter()
        .any(|r| matches!(r, ControlOutput::ReleaseMemoryOccupation(r) if !r.success)));
    assert_eq!(
        landings.lock().unwrap().len(),
        before,
        "profiler cleanup reopened Bootstrap admission"
    );
    assert!(frontend.last_load.ready_counts.unretired_transfers > 0);
    assert!(frontend.last_load.ready_counts.write_tasks_reserved > 0);
    assert!(frontend.last_load.ready_counts.landing_cleanup > 0);
}

fn unknown_dma_admission(worker: &mut Worker) -> GetAdmissionReqOutput {
    let replies_before = worker.frontend_mut().controls.len();
    worker
        .frontend_mut()
        .messages
        .push(EngineRequest::Control(Box::new(
            ControlRequest::GetAdmission(GetAdmissionReqInput {
                rid: None,
                http_worker_ipc: None,
            }),
        )));
    assert!(
        !worker.round(false).unwrap(),
        "unretired DMA allowed shutdown"
    );
    worker.frontend_mut().controls[replies_before..]
        .iter()
        .find_map(|reply| match reply {
            ControlOutput::GetAdmission(reply) => Some(reply.clone()),
            _ => None,
        })
        .expect("real native admission census")
}

enum UnknownDmaControl {
    AbortPause,
    ReleaseMemory,
    Shutdown,
}

fn unknown_dma_without_service_drain(operation: UnknownDmaControl) {
    let (mut source, mut target, network, _, claim) = unknown_dma_worker_pair();
    // Remove unrelated fixture residents before comparing exact native ownership;
    // their ordinary cancellation must not be mistaken for a lost DMA page.
    for room in 1..=9 {
        let rid = format!("r{room}");
        if rid != claim.rid {
            source
                .frontend_mut()
                .messages
                .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
                    rid,
                    request_generation: 1,
                    claim: None,
                })));
        }
    }
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: "r100".into(),
            request_generation: 1,
            claim: None,
        })));
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    let before = loop {
        let pair = [
            unknown_dma_admission(&mut source),
            unknown_dma_admission(&mut target),
        ];
        if pair.iter().all(|row| row.total_slots - row.free_slots == 1) {
            break pair;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "unrelated fixture requests did not retire: {pair:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    };
    for capacity in &before {
        assert!(capacity.success && capacity.total_blocks > capacity.available_blocks);
        assert_eq!(capacity.waiting, 0);
        assert_eq!(capacity.retracted, 0);
    }
    for worker in [&mut source, &mut target] {
        worker.frontend_mut().controls.clear();
        match operation {
            UnknownDmaControl::AbortPause => worker
                .frontend_mut()
                .messages
                .push(EngineRequest::Control(Box::new(pause("abort")))),
            UnknownDmaControl::ReleaseMemory => {
                worker
                    .frontend_mut()
                    .messages
                    .push(EngineRequest::Control(Box::new(
                        ControlRequest::ReleaseMemoryOccupation(ReleaseMemoryOccupationReqInput {
                            transition_id: None,
                            rid: None,
                            http_worker_ipc: None,
                            tags: Some(vec!["kv_cache".into(), "weights".into()]),
                        }),
                    )))
            }
            UnknownDmaControl::Shutdown => {}
        }
        // No service Drain request is issued by any branch. A shutdown signal
        // itself must enter the native stop-after-drain path rather than exit.
        assert!(!worker
            .round(matches!(operation, UnknownDmaControl::Shutdown))
            .unwrap());
        worker
            .frontend_mut()
            .messages
            .push(EngineRequest::Control(Box::new(
                ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }),
            )));
    }
    for _ in 0..20 {
        assert!(!source.round(false).unwrap());
        assert!(!target.round(false).unwrap());
    }
    for (index, worker) in [&mut source, &mut target].into_iter().enumerate() {
        let after = unknown_dma_admission(worker);
        let previous = &before[index];
        assert_eq!(
            (
                after.total_slots,
                after.free_slots,
                after.total_blocks,
                after.available_blocks
            ),
            (
                previous.total_slots,
                previous.free_slots,
                previous.total_blocks,
                previous.available_blocks
            ),
            "control released the isolated DMA owner's slot or non-reclaimable KV blocks"
        );
        let frontend = worker.frontend_mut();
        assert!(frontend
            .controls
            .iter()
            .any(|reply| { matches!(reply, ControlOutput::FlushCache(reply) if !reply.success) }));
        assert!(
            !frontend.controls.iter().any(|reply| matches!(
                reply,
                ControlOutput::PauseScheduler(_)
                    | ControlOutput::ReleaseMemoryOccupation(_)
                    | ControlOutput::Drain(_)
            )),
            "unsafe control unexpectedly completed: {:?}",
            frontend.controls
        );
        assert_eq!(frontend.last_load.ready_counts.unretired_transfers, 1);
        assert_eq!(
            frontend.last_load.ready_counts.landing_cleanup,
            u64::from(index == 0)
        );
        assert_eq!(
            frontend.last_load.ready_counts.import_preparing,
            u64::from(index == 1)
        );
        assert_eq!(
            frontend.last_load.ready_counts.write_tasks_reserved,
            u64::from(index == 0)
        );
    }
    assert!(network.lock().unwrap().uncertain_write);
}

#[test]
fn production_gate_unknown_dma_without_service_drain_abort_pause() {
    unknown_dma_without_service_drain(UnknownDmaControl::AbortPause);
}

#[test]
fn production_gate_unknown_dma_without_service_drain_memory_release() {
    unknown_dma_without_service_drain(UnknownDmaControl::ReleaseMemory);
}

#[test]
fn production_gate_unknown_dma_without_service_drain_shutdown() {
    unknown_dma_without_service_drain(UnknownDmaControl::Shutdown);
}

fn grammar_pair(
    kind: &str,
    bootstrap_token: i32,
    target_grammars: Grammars,
    deadline_after: Duration,
) -> (Worker, Worker, Arc<Mutex<Network>>) {
    let network = Arc::new(Mutex::new(Network {
        bootstrap_tokens: HashMap::from([(9, bootstrap_token)]),
        ..Network::default()
    }));
    let mut source = worker_with_grammars(
        1,
        2,
        network.clone(),
        &(1..=9).collect::<Vec<_>>(),
        100,
        Some(toy_grammars()),
    );
    let target = worker_with_grammars(2, 1, network.clone(), &[100], 100, Some(target_grammars));
    for message in &mut source.frontend_mut().messages {
        if let EngineRequest::Add(req) = message {
            if matches!(&req.rid, Some(ts_wire::StrOrList::One(rid)) if rid == "r9") {
                req.sampling_params.max_new_tokens = Some(6);
                req.sampling_params.temperature = 0.8;
                req.sampling_params.top_p = 0.9;
                req.sampling_params.seed = Some(17);
                match kind {
                    "regex" => req.sampling_params.regex = Some("ab".into()),
                    "ebnf" => req.sampling_params.ebnf = Some("root ::= \"ab\"".into()),
                    "json" => req.sampling_params.json_schema = Some(r#"{"const":"ab"}"#.into()),
                    "structural_tag" => req.sampling_params.structural_tag = Some(
                        r#"{"type":"structural_tag","format":{"type":"const_string","value":"ab"}}"#.into(),
                    ),
                    _ => unreachable!(),
                }
            }
        }
    }
    // Establish the eight held executions before starting r9's lease. Under
    // parallel test startup, those real scheduler/grammar rounds can consume
    // the entire short lease used by the expiry tests.
    let candidate = source
        .frontend_mut()
        .messages
        .iter()
        .position(|message| {
            matches!(message, EngineRequest::Add(req)
                if matches!(&req.rid, Some(ts_wire::StrOrList::One(rid)) if rid == "r9"))
        })
        .unwrap();
    let EngineRequest::Add(mut candidate) = source.frontend_mut().messages.remove(candidate) else {
        unreachable!();
    };
    let warmup_deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        source.round(false).unwrap();
        if source
            .frontend_mut()
            .notices
            .iter()
            .filter(|n| n.kind == "ExecutorHello")
            .count()
            == 8
        {
            break;
        }
        assert!(
            std::time::Instant::now() < warmup_deadline,
            "source did not establish the eight held executions before r9 admission"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    candidate.ready_deadline_unix_ms = Some(
        (std::time::SystemTime::now() + deadline_after)
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64,
    );
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::Add(candidate));
    (source, target, network)
}

fn queued_grammar_deadline(source: &mut Worker) -> std::time::SystemTime {
    let deadline = source
        .frontend_mut()
        .messages
        .iter()
        .find_map(|message| match message {
            EngineRequest::Add(req)
                if matches!(&req.rid, Some(ts_wire::StrOrList::One(rid)) if rid == "r9") =>
            {
                req.ready_deadline_unix_ms
            }
            _ => None,
        })
        .unwrap();
    std::time::UNIX_EPOCH + Duration::from_millis(deadline)
}

fn wait_for_grammar_preparation(
    source: &mut Worker,
    target: &mut Worker,
    network: &Arc<Mutex<Network>>,
) -> std::time::SystemTime {
    let deadline = queued_grammar_deadline(source);
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        source.round(false).unwrap();
        target.round(false).unwrap();
        assert!(
            network.lock().unwrap().imports_started.is_empty(),
            "preparation was not observed before the native import started"
        );
        let source_load = source.frontend_mut().last_load;
        let target_load = target.frontend_mut().last_load;
        if target_load.ready_counts.import_preparing == 1 {
            return deadline;
        }
        // An initial probe can precede r9 becoming Ready. Its ordinary query
        // timeout is 300 ms, already longer than 200 one-ms test rounds. Wait
        // for the real state transition, bounded by the unchanged request lease.
        let now = std::time::SystemTime::now();
        assert!(
            now < deadline && std::time::Instant::now() < wait_deadline,
            "no grammar preparation before deadline: now={now:?}, deadline={deadline:?}, source={source_load:?}, target={target_load:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn wait_past_grammar_deadline(deadline: std::time::SystemTime) {
    while let Ok(remaining) = deadline.duration_since(std::time::SystemTime::now()) {
        std::thread::sleep(remaining + Duration::from_millis(1));
    }
}

#[test]
fn ready_grammar_remote_import_replays_the_bootstrap_once() {
    // Starting a fresh matcher would emit the prefix again; replaying P's
    // prefix twice would fail. The fake GPU samples the native matcher's mask.
    for kind in ["regex", "ebnf", "json", "structural_tag"] {
        let (mut source, mut target, network) = grammar_pair(
            kind,
            if kind == "json" { 4 } else { 0 },
            toy_grammars(),
            Duration::from_secs(20),
        );
        wait_for_grammar_preparation(&mut source, &mut target, &network);
        let mut accepted = false;
        for _ in 0..400 {
            source.round(false).unwrap();
            target.round(false).unwrap();
            if !accepted {
                if let Some(claim) = target
                    .frontend_mut()
                    .notices
                    .iter()
                    .find(|n| n.kind == "ExecutorHello")
                    .map(|n| n.claim.clone())
                {
                    assert_eq!(claim.rid, "r9");
                    target
                        .frontend_mut()
                        .messages
                        .push(EngineRequest::ExecutorAccepted(Box::new(claim)));
                    accepted = true;
                }
            }
            if target
                .frontend_mut()
                .output
                .iter()
                .any(|o| o.rid == "r9" && o.finish_reason.is_some())
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            network.lock().unwrap().writes.len(),
            1,
            "{kind}: no remote write or duplicate write"
        );
        let tokens: Vec<_> = target
            .frontend_mut()
            .output
            .iter()
            .filter(|o| o.rid == "r9")
            .flat_map(|o| o.output_ids.clone())
            .collect();
        let expected: &[i32] = if kind == "json" {
            &[0, 1, 4, 8]
        } else {
            &[1, 8]
        };
        assert_eq!(
            tokens, expected,
            "{kind}: target did not continue the grammar after P's token"
        );
        assert!(!source.frontend_mut().output.iter().any(|o| o.rid == "r9"));
        assert!(target
            .frontend_mut()
            .output
            .iter()
            .any(|o| o.rid == "r9" && o.finish_reason == Some("stop")));
    }
}

#[test]
fn ready_grammar_target_compile_failure_leaves_the_source_live() {
    let mut grammars = toy_grammars();
    let key = GrammarKey {
        kind: "regex",
        source: "ab".into(),
    };
    for _ in 0..3 {
        grammars.record_timeout(&key, "test exhausted the real compiler retry budget");
    }
    let (mut source, mut target, network) =
        grammar_pair("regex", 0, grammars, Duration::from_secs(20));
    let deadline = queued_grammar_deadline(&mut source);
    let wait_deadline = std::time::Instant::now() + Duration::from_secs(10);
    let target_releases = network.lock().unwrap().releases[&2].clone();
    loop {
        source.round(false).unwrap();
        target.round(false).unwrap();
        // A cached compiler failure admits and releases r9 in one round, so
        // Preparing need not appear in a load report. Observe the real
        // data-plane retirement instead of passing before the first pull.
        if let Some((_, generated)) = target_releases
            .lock()
            .unwrap()
            .iter()
            .find(|(rid, _)| rid == "r9")
        {
            assert_eq!(*generated, 0, "the rejected import executed a forward");
            break;
        }
        assert!(
            std::time::SystemTime::now() < deadline && std::time::Instant::now() < wait_deadline,
            "the target never retired its rejected grammar admission"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        network.lock().unwrap().imports_started.is_empty(),
        "a failed grammar allocated a KV landing"
    );
    assert!(network.lock().unwrap().writes.is_empty());
    assert!(
        !target.frontend_mut().output.iter().any(|o| o.rid == "r9"),
        "an unaccepted executor published a terminal result"
    );
    assert!(!source.frontend_mut().output.iter().any(|o| o.rid == "r9"));
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    let claim = source
        .frontend_mut()
        .notices
        .iter()
        .find(|n| n.kind == "ExecutorHello")
        .unwrap()
        .claim
        .clone();
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ExecutorAccepted(Box::new(claim)));
    for _ in 0..30 {
        source.round(false).unwrap();
    }
    assert!(
        source
            .frontend_mut()
            .notices
            .iter()
            .any(|n| n.kind == "ExecutorHello" && n.claim.rid == "r9"),
        "the source lost ownership after target preparation failed"
    );
}

#[test]
fn ready_grammar_cancel_during_preparation_cannot_claim_or_publish() {
    let (mut source, mut target, network) =
        grammar_pair("regex", 0, toy_grammars(), Duration::from_secs(20));
    wait_for_grammar_preparation(&mut source, &mut target, &network);
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    assert!(network.lock().unwrap().imports_started.is_empty());
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::Control(Box::new(pause("abort"))));
    for _ in 0..20 {
        target.round(false).unwrap();
    }
    assert!(
        network.lock().unwrap().imports_started.is_empty(),
        "cancelled grammar preparation reached the transfer allocator"
    );
    assert!(network.lock().unwrap().writes.is_empty());
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    assert!(!target.frontend_mut().output.iter().any(|o| o.rid == "r9"));
    assert!(
        !target.frontend_mut().controls.is_empty(),
        "the drain retained a cancelled grammar request"
    );
}

#[test]
fn ready_grammar_rejects_an_invalid_bootstrap_before_claim() {
    // x is outside the regex's initial mask. No destination KV may be exposed
    // and no imported output may appear, even though P sent a valid token id.
    let (mut source, mut target, network) =
        grammar_pair("regex", 5, toy_grammars(), Duration::from_secs(20));
    wait_for_grammar_preparation(&mut source, &mut target, &network);
    for _ in 0..100 {
        source.round(false).unwrap();
        target.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(network.lock().unwrap().imports_started.is_empty());
    assert!(network.lock().unwrap().writes.is_empty());
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    assert!(!target.frontend_mut().output.iter().any(|o| o.rid == "r9"));
    assert!(!source
        .frontend_mut()
        .notices
        .iter()
        .any(|n| n.kind == "ClaimConfirmed" && n.claim.executor_id == "2"));
}

#[test]
fn ready_grammar_expired_preparation_cannot_start_a_transfer() {
    let (mut source, mut target, network) =
        grammar_pair("regex", 0, toy_grammars(), Duration::from_secs(2));
    let deadline = wait_for_grammar_preparation(&mut source, &mut target, &network);
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    assert!(network.lock().unwrap().imports_started.is_empty());
    // Compilation may finish during the pause, but an expired preparation must
    // never acquire the target's KV grant or send a Claim afterwards.
    wait_past_grammar_deadline(deadline);
    for _ in 0..20 {
        target.round(false).unwrap();
    }
    assert!(network.lock().unwrap().imports_started.is_empty());
    assert!(network.lock().unwrap().writes.is_empty());
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    assert!(!target.frontend_mut().output.iter().any(|o| o.rid == "r9"));
}

#[test]
fn ready_grammar_expired_withheld_import_cannot_reuse_the_next_admission() {
    let (mut source, mut target, network) =
        grammar_pair("regex", 0, toy_grammars(), Duration::from_secs(2));
    let deadline = wait_for_grammar_preparation(&mut source, &mut target, &network);
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::Control(Box::new(pause("keep"))));
    // Finish the native grammar compile while the scheduler withholds admission.
    for _ in 0..100 {
        target.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(network.lock().unwrap().imports_started.is_empty());
    wait_past_grammar_deadline(deadline);
    target.round(false).unwrap();
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    let wire = network.lock().unwrap().wires[&2].clone();
    wire.lock().unwrap().rooms.insert(
        109,
        WireRoom {
            sent: Some(1),
            sent_by: vec![0],
            ..WireRoom::default()
        },
    );
    let mut replacement = disaggregated("r9", 109, 8, 4);
    replacement.sampling_params.temperature = 0.8;
    replacement.sampling_params.regex = Some("ba".into());
    replacement.sampling_params.seed = Some(739);
    replacement.ready_generation = Some(2);
    replacement.ready_deadline_unix_ms = Some(
        (std::time::SystemTime::now() + Duration::from_secs(20))
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64,
    );
    replacement.ready_reply_route = Some("replacement-route".into());
    target.frontend_mut().messages.extend([
        // Resume applies immediately, while the old withheld queue drains only
        // after this batch has registered the replacement admission.
        EngineRequest::Control(Box::new(resume())),
        EngineRequest::Add(Box::new(replacement)),
    ]);
    let mut accepted = false;
    for _ in 0..200 {
        target.round(false).unwrap();
        if !accepted {
            if let Some(claim) = target
                .frontend_mut()
                .notices
                .iter()
                .find(|n| {
                    n.kind == "ExecutorHello"
                        && n.claim.rid == "r9"
                        && n.claim.request_generation == 2
                })
                .map(|n| n.claim.clone())
            {
                target
                    .frontend_mut()
                    .messages
                    .push(EngineRequest::ExecutorAccepted(Box::new(claim)));
                accepted = true;
            }
        }
        if target
            .frontend_mut()
            .output
            .iter()
            .any(|o| o.rid == "r9" && o.finish_reason.is_some())
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let room = wire.lock().unwrap().rooms.get(&109).map(|r| {
        (
            r.decode_registered,
            r.preallocated,
            r.sent,
            r.cancel_pending,
        )
    });
    let adapter = target.frontend_mut();
    assert!(
        accepted,
        "a released import's old submission prevented the new admission; notices={:?}; outputs={:?}; load={:?}; controls={:?}; room={room:?}",
        adapter.notices, adapter.output, adapter.last_load, adapter.controls
    );
    let tokens: Vec<_> = target
        .frontend_mut()
        .output
        .iter()
        .filter(|o| o.rid == "r9")
        .flat_map(|o| o.output_ids.clone())
        .collect();
    assert_eq!(
        tokens,
        [0, 8],
        "the replacement must continue ba after its own b bootstrap"
    );
    assert!(target
        .frontend_mut()
        .output
        .iter()
        .filter(|o| o.rid == "r9")
        .all(|o| o
            .ready_output
            .as_ref()
            .is_some_and(|r| r.request_generation == 2)));
}

fn atomic_request(
    request: Box<ts_wire::TokenizedGenerateReqInput>,
    attempt_nonce: &str,
) -> EngineRequest {
    EngineRequest::TryAdd(Box::new(ts_wire::TryAddReqInput {
        attempt_nonce: attempt_nonce.to_owned(),
        request: *request,
    }))
}

// Authoritative admission exercises the real native slot and page owners. The
// two requests represent independent frontend candidates for one last slot.
#[test]
fn atomic_admission_two_frontends_share_one_last_native_landing() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &(1..=17).collect::<Vec<_>>(), 100);
    let candidates = source.frontend_mut().messages.split_off(15);
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    let before = unknown_dma_admission(&mut source);
    assert_eq!(before.free_slots, 1);
    let candidates = candidates
        .into_iter()
        .enumerate()
        .map(|(index, request)| match request {
            EngineRequest::Add(request) => atomic_request(request, &format!("candidate-{index}")),
            _ => unreachable!(),
        })
        .collect::<Vec<_>>();
    let mut retry = candidates[1].clone();
    let EngineRequest::TryAdd(attempt) = &mut retry else {
        unreachable!()
    };
    attempt.attempt_nonce = "retry-after-busy".into();
    source.frontend_mut().messages.extend(candidates);
    source.round(false).unwrap();
    let replies = &source.frontend_mut().admissions;
    let mut identities = replies
        .iter()
        .map(|r| (r.rid.as_str(), r.attempt_nonce.as_str(), r.status.as_str()))
        .collect::<Vec<_>>();
    // Busy is answered while scanning input, whereas Accepted follows data
    // plane registration. Their order does not change per-request ownership.
    identities.sort_unstable();
    assert_eq!(
        identities,
        [
            ("r16", "candidate-0", "accepted"),
            ("r17", "candidate-1", "busy")
        ]
    );
    let full = unknown_dma_admission(&mut source);
    assert_eq!(full.free_slots, 0);
    assert!(!network.lock().unwrap().wires[&1]
        .lock()
        .unwrap()
        .slots
        .contains_key("r17"));
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: "r1".into(),
            request_generation: 1,
            claim: None,
        })));
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    assert_eq!(unknown_dma_admission(&mut source).free_slots, 1);
    source.frontend_mut().messages.push(retry);
    source.round(false).unwrap();
    assert_eq!(
        source.frontend_mut().admissions.last().unwrap().status,
        "accepted"
    );
    assert_eq!(
        source
            .frontend_mut()
            .admissions
            .last()
            .unwrap()
            .attempt_nonce,
        "retry-after-busy"
    );
    assert_eq!(unknown_dma_admission(&mut source).free_slots, 0);
}

#[test]
fn atomic_admission_invalid_and_drained_attempts_leave_capacity_unchanged() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &[1, 2], 100);
    let mut candidates = std::mem::take(&mut source.frontend_mut().messages);
    let EngineRequest::Add(mut invalid) = candidates.remove(0) else {
        unreachable!()
    };
    invalid.input_ids = Some(vec![-1]);
    let before = unknown_dma_admission(&mut source);
    source
        .frontend_mut()
        .messages
        .push(atomic_request(invalid, "invalid-prompt"));
    source.round(false).unwrap();
    assert_eq!(source.frontend_mut().admissions[0].status, "rejected");
    assert_eq!(
        source.frontend_mut().admissions[0].attempt_nonce,
        "invalid-prompt"
    );
    assert_eq!(
        unknown_dma_admission(&mut source).free_slots,
        before.free_slots
    );
    assert!(network.lock().unwrap().landings[&1]
        .lock()
        .unwrap()
        .is_empty());
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::Control(Box::new(ControlRequest::Drain(
            ts_wire::control::DrainReqInput {
                rid: None,
                http_worker_ipc: None,
            },
        ))));
    source.round(false).unwrap();
    let EngineRequest::Add(request) = candidates.remove(0) else {
        unreachable!()
    };
    source
        .frontend_mut()
        .messages
        .push(atomic_request(request, "drained-attempt"));
    source.round(false).unwrap();
    assert_eq!(
        source.frontend_mut().admissions.last().unwrap().status,
        "busy"
    );
    assert_eq!(
        source
            .frontend_mut()
            .admissions
            .last()
            .unwrap()
            .attempt_nonce,
        "drained-attempt"
    );
    assert_eq!(
        unknown_dma_admission(&mut source).free_slots,
        before.free_slots
    );
    assert!(network.lock().unwrap().landings[&1]
        .lock()
        .unwrap()
        .is_empty());
}

#[test]
fn atomic_admission_unknown_dma_never_creates_another_landing() {
    let (mut source, mut target, network, _, _) = unknown_dma_worker_pair();
    let before = unknown_dma_admission(&mut source);
    let mut candidate = disaggregated("atomic-after-unknown", 500, 8, 4);
    candidate.sampling_params.temperature = 0.0;
    candidate.ready_generation = Some(1);
    candidate.ready_deadline_unix_ms = Some(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 20_000,
    );
    candidate.ready_reply_route = Some("route-atomic-after-unknown".into());
    let landed = network.lock().unwrap().landings[&1].lock().unwrap().len();
    source
        .frontend_mut()
        .messages
        .push(atomic_request(Box::new(candidate), "unknown-dma-attempt"));
    source.round(false).unwrap();
    target.round(false).unwrap();
    assert_eq!(
        source.frontend_mut().admissions.last().unwrap().status,
        "busy"
    );
    assert_eq!(
        source
            .frontend_mut()
            .admissions
            .last()
            .unwrap()
            .attempt_nonce,
        "unknown-dma-attempt"
    );
    let after = unknown_dma_admission(&mut source);
    assert_eq!(after.free_slots, before.free_slots);
    assert_eq!(after.available_blocks, before.available_blocks);
    assert_eq!(
        network.lock().unwrap().landings[&1].lock().unwrap().len(),
        landed
    );
    assert!(
        source
            .frontend_mut()
            .last_load
            .ready_counts
            .unretired_transfers
            > 0
    );
}

#[test]
fn atomic_admission_duplicate_rid_replies_keep_each_attempt_nonce() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &[1], 100);
    let EngineRequest::Add(request) = source.frontend_mut().messages.remove(0) else {
        unreachable!()
    };
    source.frontend_mut().messages.extend([
        atomic_request(request.clone(), "first-attempt"),
        atomic_request(request, "duplicate-attempt"),
    ]);
    source.round(false).unwrap();
    let replies = &source.frontend_mut().admissions;
    let mut actual = replies
        .iter()
        .map(|r| (r.rid.as_str(), r.attempt_nonce.as_str(), r.status.as_str()))
        .collect::<Vec<_>>();
    actual.sort_unstable();
    assert_eq!(
        actual,
        [
            ("r1", "duplicate-attempt", "rejected"),
            ("r1", "first-attempt", "accepted")
        ]
    );
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    let census = unknown_dma_admission(&mut source);
    assert_eq!(census.total_slots - census.free_slots, 1);
    assert_eq!(
        network.lock().unwrap().landings[&1].lock().unwrap().len(),
        1
    );
}

fn arrival_after_idle(worker: &mut Worker) -> (Box<ts_wire::TokenizedGenerateReqInput>, u64) {
    let EngineRequest::Add(request) = worker.frontend_mut().messages.remove(0) else {
        unreachable!()
    };
    // Complete an actual idle round. The next request arrives after that
    // round's clock, rather than sharing an accidentally equal millisecond.
    worker.round(false).unwrap();
    let unix_ms = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
    };
    let idle_completed_at = unix_ms();
    let limit = std::time::Instant::now() + Duration::from_secs(1);
    let arrived_at = loop {
        let now = unix_ms();
        if now > idle_completed_at {
            break now;
        }
        assert!(
            std::time::Instant::now() < limit,
            "wall clock did not advance"
        );
        std::thread::yield_now();
    };
    (request, arrived_at)
}

#[test]
fn atomic_admission_refreshes_deadline_clock_after_idle() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &[1], 100);
    let (mut request, arrived_at) = arrival_after_idle(&mut source);
    request.ready_deadline_unix_ms = Some(arrived_at + REQUEST_TIMEOUT_MS);
    source
        .frontend_mut()
        .messages
        .push(atomic_request(request, "fresh-after-idle"));
    source.round(false).unwrap();
    let replies = &source.frontend_mut().admissions;
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].attempt_nonce, "fresh-after-idle");
    assert_eq!(replies[0].status, "accepted", "{:?}", replies[0]);
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    assert_eq!(
        network.lock().unwrap().landings[&1].lock().unwrap().len(),
        1
    );
    assert!(source
        .frontend_mut()
        .notices
        .iter()
        .any(|notice| notice.kind == "ExecutorHello" && notice.claim.rid == "r1"));
}

#[test]
fn ordinary_ready_admission_refreshes_deadline_clock_after_idle() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network.clone(), &[1], 100);
    let (mut request, arrived_at) = arrival_after_idle(&mut source);
    request.ready_deadline_unix_ms = Some(arrived_at + REQUEST_TIMEOUT_MS);
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::Add(request));
    for _ in 0..12 {
        source.round(false).unwrap();
    }
    assert_eq!(
        network.lock().unwrap().landings[&1].lock().unwrap().len(),
        1
    );
    assert!(source
        .frontend_mut()
        .notices
        .iter()
        .any(|notice| notice.kind == "ExecutorHello" && notice.claim.rid == "r1"));
}

#[test]
fn atomic_admission_preserves_deadline_bounds_after_idle() {
    for expired in [true, false] {
        let network = Arc::new(Mutex::new(Network::default()));
        let mut source = worker(1, 2, network.clone(), &[1], 100);
        let (mut request, arrived_at) = arrival_after_idle(&mut source);
        request.ready_deadline_unix_ms = Some(if expired {
            arrived_at - 1
        } else {
            arrived_at + 2 * REQUEST_TIMEOUT_MS
        });
        let before = unknown_dma_admission(&mut source);
        source
            .frontend_mut()
            .messages
            .push(atomic_request(request, "invalid-deadline"));
        source.round(false).unwrap();
        let replies = &source.frontend_mut().admissions;
        assert_eq!(replies.len(), 1);
        assert_eq!(replies[0].attempt_nonce, "invalid-deadline");
        assert_eq!(replies[0].status, "rejected", "{:?}", replies[0]);
        assert!(replies[0]
            .message
            .as_ref()
            .unwrap()
            .contains("deadline expired or exceeds the configured limit"));
        let after = unknown_dma_admission(&mut source);
        assert_eq!(after.free_slots, before.free_slots);
        assert_eq!(after.available_blocks, before.available_blocks);
        assert!(network.lock().unwrap().landings[&1]
            .lock()
            .unwrap()
            .is_empty());
    }
}

#[test]
fn source_cancel_retires_a_target_prepared_before_exclusive_claim() {
    let (mut source, mut target, network) =
        grammar_pair("regex", 0, toy_grammars(), Duration::from_secs(20));
    let request_deadline = wait_for_grammar_preparation(&mut source, &mut target, &network);
    let mut held_claims = Vec::new();
    let hold_claims = |held: &mut Vec<Vec<u8>>| {
        let mut net = network.lock().unwrap();
        net.inboxes.entry(1).or_default().retain(|raw| {
            let message: serde_json::Value = serde_json::from_slice(raw).unwrap();
            let is_claim = message["sender"]["instance"] == "2"
                && message["message"]
                    .get("Claim")
                    .is_some_and(|claim| claim["id"]["rid"] == "r9");
            if is_claim {
                held.push(raw.clone());
            }
            !is_claim
        });
    };
    let prepared_by = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        target.round(false).unwrap();
        hold_claims(&mut held_claims);
        source.round(false).unwrap();
        if !held_claims.is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < prepared_by,
            "the real target never prepared its native landing before Claim"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        1
    );
    assert!(network
        .lock()
        .unwrap()
        .imports_started
        .iter()
        .any(|id| id.rid == "r9"));
    assert!(
        network.lock().unwrap().writes.is_empty(),
        "a held Claim must not grant source WRITE ownership"
    );
    assert!(!source
        .frontend_mut()
        .notices
        .iter()
        .any(|notice| notice.kind == "ClaimConfirmed"
            && notice.claim.rid == "r9"
            && notice.claim.executor_id == "2"));
    let released = network.lock().unwrap().releases[&2].clone();
    assert!(!released.lock().unwrap().iter().any(|(rid, _)| rid == "r9"));
    assert!(
        std::time::SystemTime::now() + Duration::from_secs(3) < request_deadline,
        "test setup did not preserve a cancellation window before the original deadline"
    );
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: "r9".into(),
            request_generation: 1,
            claim: None,
        })));
    let retired_by = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        target.round(false).unwrap();
        hold_claims(&mut held_claims);
        source.round(false).unwrap();
        if target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing
            == 0
            && released.lock().unwrap().iter().any(|(rid, _)| rid == "r9")
        {
            assert!(
                std::time::SystemTime::now() < request_deadline,
                "natural request expiry cannot prove source-driven preparation retirement"
            );
            break;
        }
        assert!(
            std::time::Instant::now() < retired_by,
            "source cancellation left its described target's native preparation alive beyond 2s without an exclusive claim"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(network.lock().unwrap().writes.is_empty());
    assert!(!target
        .frontend_mut()
        .notices
        .iter()
        .any(|notice| notice.kind == "ExecutorHello" && notice.claim.rid == "r9"));
    assert!(!target
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == "r9"));
}

fn idle_peer_pair() -> (Worker, Worker, Arc<Mutex<Network>>) {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut first = worker(1, 2, network.clone(), &[100], 100);
    let mut second = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..40 {
        first.round(false).unwrap();
        second.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        network
            .lock()
            .unwrap()
            .sent_identities
            .iter()
            .any(
                |identity| matches!(identity.kind, ts_pd::ready::ControlMessageKind::Probe)
                    && identity.sender.instance == "1"
            ),
        "the surviving peer must really be probing before the shutdown"
    );
    (first, second, network)
}

fn request_service_drain(worker: &mut Worker) {
    worker
        .frontend_mut()
        .messages
        .push(EngineRequest::Control(Box::new(ControlRequest::Drain(
            ts_wire::control::DrainReqInput {
                rid: None,
                http_worker_ipc: None,
            },
        ))));
}

fn service_drain_acknowledged(worker: &mut Worker) -> bool {
    worker
        .frontend_mut()
        .controls
        .iter()
        .any(|output| matches!(output, ControlOutput::Drain(_)))
}

#[test]
fn native_drain_waits_until_a_live_peer_processes_the_retirement_fence() {
    let (mut survivor, mut retiring, _) = idle_peer_pair();
    request_service_drain(&mut retiring);
    for _ in 0..8 {
        retiring.round(false).unwrap();
    }
    assert!(
        !service_drain_acknowledged(&mut retiring),
        "local idle is not proof that a live peer stopped sending control messages"
    );
    let until = std::time::Instant::now() + Duration::from_secs(2);
    while !service_drain_acknowledged(&mut retiring) && std::time::Instant::now() < until {
        survivor.round(false).unwrap();
        retiring.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        service_drain_acknowledged(&mut retiring),
        "positive peer retirement must complete without blocking the event loop"
    );
}

#[test]
fn a_peer_never_probes_an_endpoint_after_its_native_drain_acknowledgement() {
    let (mut survivor, mut retiring, network) = idle_peer_pair();
    request_service_drain(&mut retiring);
    let until = std::time::Instant::now() + Duration::from_secs(2);
    while !service_drain_acknowledged(&mut retiring) && std::time::Instant::now() < until {
        survivor.round(false).unwrap();
        retiring.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        service_drain_acknowledged(&mut retiring),
        "retiring endpoint did not complete Drain"
    );
    let sent_before_exit = network.lock().unwrap().sent_identities.len();
    // No more target rounds: its native control endpoint is now gone. The
    // survivor runs beyond the real query timeout and retry interval.
    let until = std::time::Instant::now() + Duration::from_millis(650);
    while std::time::Instant::now() < until {
        survivor.round(false).unwrap();
        std::thread::sleep(Duration::from_millis(1));
    }
    let network = network.lock().unwrap();
    let late_probes = network.sent_identities[sent_before_exit..]
        .iter()
        .filter(|identity| {
            matches!(identity.kind, ts_pd::ready::ControlMessageKind::Probe)
                && identity.sender.instance == "1"
        })
        .count();
    assert_eq!(
        late_probes, 0,
        "an acknowledged native exit must not leave stale peer probes queued for its endpoint"
    );
}

#[test]
fn simultaneous_native_peer_drains_reach_their_own_positive_retirement_fences() {
    let (mut first, mut second, _) = idle_peer_pair();
    request_service_drain(&mut first);
    request_service_drain(&mut second);
    let until = std::time::Instant::now() + Duration::from_secs(2);
    while std::time::Instant::now() < until {
        first.round(false).unwrap();
        second.round(false).unwrap();
        if service_drain_acknowledged(&mut first) && service_drain_acknowledged(&mut second) {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("simultaneous native peer drains did not complete their positive fences");
}

#[test]
fn source_revoke_before_target_admit_retires_native_preparation_without_python_release() {
    let (mut source, mut target, network, _late_local_requests) = last_slot_pull();

    // last_slot_pull stops immediately after the real source queues a Description.
    // Remove the entire original inbox so the target cannot admit it yet. Preserve
    // duplicated frames: the transport deliberately delivers every message twice.
    let description_inbox = network.lock().unwrap().inboxes.remove(&2).unwrap();
    let lease: ts_wire::PreparationLeaseId = description_inbox
        .iter()
        .find_map(|raw| {
            let frame: serde_json::Value = serde_json::from_slice(raw).unwrap();
            frame["message"].get("Description").map(|description| {
                assert_eq!(frame["sender"]["instance"], "1");
                serde_json::from_value(description["lease"].clone()).unwrap()
            })
        })
        .expect("fixture must have produced a real source Description");
    assert_eq!(lease.target_id, "2");
    assert_eq!(lease.landing_id, "1");
    assert_eq!(
        lease.rid, "r9",
        "fixture must still offer its ninth source request"
    );

    // The explicit capacity query runs while that Description is withheld.
    // It is only a global supporting census; the exact admission proof below
    // is the authoritative per-request slot/KV/owner retirement assertion.
    let before = unknown_dma_admission(&mut target);
    let releases = network.lock().unwrap().releases[&2].clone();
    assert!(!releases
        .lock()
        .unwrap()
        .iter()
        .any(|(rid, _)| rid == &lease.rid));
    assert!(!network
        .lock()
        .unwrap()
        .imports_started
        .iter()
        .any(|id| id.rid == lease.rid));

    // Drive the ordinary source cancellation path. The source retains its exact
    // preparation lease and emits a genuine matching revocation; no JSON control
    // message, cancellation flag or Python KeyError is manufactured by this test.
    source
        .frontend_mut()
        .messages
        .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
            rid: lease.rid.clone(),
            request_generation: lease.request_generation,
            claim: None,
        })));
    let setup_deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        source.round(false).unwrap();
        let has_revoke = network
            .lock()
            .unwrap()
            .inboxes
            .get(&2)
            .is_some_and(|inbox| {
                inbox.iter().any(|raw| {
                    let frame: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    frame["sender"]["instance"] == "1"
                        && frame["message"]
                            .get("PreparationRevoke")
                            .is_some_and(|value| {
                                serde_json::from_value::<ts_wire::PreparationLeaseId>(value.clone())
                                    .unwrap()
                                    == lease
                            })
                })
            });
        if has_revoke {
            break;
        }
        assert!(
            std::time::Instant::now() < setup_deadline,
            "ordinary source cancellation did not emit the exact revocation"
        );
        // No sleep: preserve the real target query's 300ms lifetime. If the query
        // expires under an overloaded test host, the NativeRetired assertion below
        // fails instead of accepting a NoAllocation/Quiescent false positive.
    }

    {
        let mut net = network.lock().unwrap();
        let after_description = net.inboxes.remove(&2).unwrap_or_default();
        let mut same_round = description_inbox;
        same_round.extend(after_description);
        net.inboxes.insert(2, same_round);
    }

    // Both authentic messages are consumed in one real target event-loop round.
    // This must not release a Python/FakeDevice owner that was never admitted.
    target.round(false).unwrap();
    assert!(
        !releases
            .lock()
            .unwrap()
            .iter()
            .any(|(rid, _)| rid == &lease.rid),
        "unregistered target preparation was sent to data-plane release"
    );
    assert!(
        !network
            .lock()
            .unwrap()
            .imports_started
            .iter()
            .any(|id| id.rid == lease.rid),
        "a revoked-before-admit preparation must not begin an ordinary import"
    );
    assert!(
        !network
            .lock()
            .unwrap()
            .writes
            .iter()
            .any(|id| id.rid == lease.rid),
        "source cancellation before target admission cannot start a KV write"
    );

    let retired_deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut retired: Option<ts_wire::PreparationRetiredProof> = None;
    let mut confirmed = false;
    loop {
        // A NativeRetired proof is queued by publish_retirements at the end of a
        // round and sent through the ordinary preparation protocol on the next.
        target.round(false).unwrap();
        {
            let net = network.lock().unwrap();
            for raw in net.inboxes.get(&1).into_iter().flatten() {
                let frame: serde_json::Value = serde_json::from_slice(raw).unwrap();
                if let Some(value) = frame["message"].get("PreparationReleased") {
                    let proof: ts_wire::PreparationRetiredProof =
                        serde_json::from_value(value.clone()).unwrap();
                    if proof.lease == lease {
                        assert!(proof.is_valid());
                        match &proof.disposition {
                            ts_wire::PreparationDisposition::NativeRetired(native) => {
                                assert_eq!(native.rid, lease.rid);
                                assert!(native.admission_id > 0);
                                assert_eq!(native.observer_id, "2");
                                assert_eq!(native.replica_ranks, vec![0]);
                                assert_eq!(native.outcome, "cancelled");
                                assert!(
                                    native.remaining.is_zero(),
                                    "native request/slot/reservation/write/transfer owners remain"
                                );
                            }
                            other => {
                                panic!("test did not exercise actual native reservation: {other:?}")
                            }
                        }
                        retired = Some(proof);
                    }
                }
            }
        }
        source.round(false).unwrap();
        {
            let net = network.lock().unwrap();
            confirmed |= net.inboxes.get(&2).into_iter().flatten().any(|raw| {
                let frame: serde_json::Value = serde_json::from_slice(raw).unwrap();
                frame["message"]
                    .get("PreparationConfirmed")
                    .is_some_and(|value| {
                        serde_json::from_value::<ts_wire::PreparationLeaseId>(value.clone())
                            .unwrap()
                            == lease
                    })
            });
        }
        if retired.is_some() && confirmed {
            break;
        }
        assert!(
            std::time::Instant::now() < retired_deadline,
            "exact target native retirement proof and source confirmation did not complete"
        );
    }
    target.round(false).unwrap(); // Consume the source's exact confirmation.
    let after = unknown_dma_admission(&mut target);
    assert!(
        after.free_slots >= before.free_slots,
        "revoked preparation retained native request-pool capacity"
    );
    assert!(
        after.available_blocks >= before.available_blocks,
        "revoked preparation retained non-reclaimable native KV capacity"
    );
    assert_eq!(
        target
            .frontend_mut()
            .last_load
            .ready_counts
            .import_preparing,
        0
    );
    assert!(
        !releases
            .lock()
            .unwrap()
            .iter()
            .any(|(rid, _)| rid == &lease.rid),
        "no release of the never-admitted Python owner may appear in later rounds"
    );
    assert!(!target
        .frontend_mut()
        .notices
        .iter()
        .any(|notice| notice.kind == "ExecutorHello" && notice.claim.rid == lease.rid));
    assert!(!target
        .frontend_mut()
        .output
        .iter()
        .any(|row| row.rid == lease.rid));
}

#[test]
fn admission_session_seal_blocks_late_native_submission() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network, &[], 100);
    let mut request = disaggregated("never-sent", 500, 8, 4);
    request.ready_generation = Some(37);
    request.retirement_nonce = Some("never-sent:decode".into());
    request.ready_reply_route = Some("route-never-sent".into());
    request.ready_deadline_unix_ms = Some(
        u64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap()
            + 20_000,
    );
    let session = ts_wire::RequestAdmissionSession {
        rid: "never-sent".into(),
        request_generation: 37,
        retirement_nonce: "never-sent:decode".into(),
        deadline_unix_ms: request.ready_deadline_unix_ms.unwrap(),
    };
    source.frontend_mut().messages.extend([
        EngineRequest::SealAdmission(Box::new(ts_wire::AdmissionSealRequest {
            seal_id: "seal-first".into(),
            session: session.clone(),
        })),
        atomic_request(Box::new(request), "late-attempt"),
    ]);
    source.round(false).unwrap();
    let frontend = source.frontend_mut();
    let proof = frontend.admission_seals[0]
        .not_submitted
        .as_ref()
        .expect("actual native absence proof");
    assert_eq!(proof.session, session);
    assert_eq!(proof.replica_ranks, vec![0]);
    assert!(proof.remaining.is_zero());
    assert_ne!(frontend.admissions[0].status, "accepted");
}

#[test]
fn admission_session_seal_never_certifies_an_accepted_request_as_empty() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network, &[], 100);
    let mut request = disaggregated("accepted-seal", 501, 8, 4);
    request.ready_generation = Some(38);
    request.retirement_nonce = Some("accepted-seal:decode".into());
    request.ready_reply_route = Some("route-accepted-seal".into());
    request.ready_deadline_unix_ms = Some(
        u64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis(),
        )
        .unwrap()
            + 20_000,
    );
    let session = ts_wire::RequestAdmissionSession {
        rid: "accepted-seal".into(),
        request_generation: 38,
        retirement_nonce: "accepted-seal:decode".into(),
        deadline_unix_ms: request.ready_deadline_unix_ms.unwrap(),
    };
    source.frontend_mut().messages.extend([
        atomic_request(Box::new(request), "first-attempt"),
        EngineRequest::SealAdmission(Box::new(ts_wire::AdmissionSealRequest {
            seal_id: "seal-after-accept".into(),
            session,
        })),
    ]);
    source.round(false).unwrap();
    let frontend = source.frontend_mut();
    assert_eq!(frontend.admissions[0].status, "accepted");
    assert!(frontend.admission_seals[0].not_submitted.is_none());
    assert!(frontend.admission_seals[0].native_admission_id.is_some());
}

#[test]
fn admission_session_seal_requires_the_complete_native_replica() {
    let network = Arc::new(Mutex::new(Network::default()));
    let (listeners, addresses) = mesh_listeners(2);
    let workers: Vec<_> = listeners
        .into_iter()
        .enumerate()
        .map(|(rank, listener)| {
            let network = network.clone();
            let addresses = addresses.clone();
            std::thread::spawn(move || {
                let ranks = Ranks {
                    mesh: Mesh::connect(rank, listener, &addresses, Duration::from_secs(5))
                        .unwrap(),
                    replica: Group::new(1, vec![0, 1], rank).unwrap(),
                    pp: None,
                    dp: None,
                    ep: None,
                };
                let (mut worker, _) = worker_on_mesh(1, 2, network, &[], 100, ranks, None);
                if rank == 0 {
                    worker
                        .frontend_mut()
                        .messages
                        .push(EngineRequest::SealAdmission(Box::new(
                            ts_wire::AdmissionSealRequest {
                                seal_id: "all-rank-seal".into(),
                                session: ts_wire::RequestAdmissionSession {
                                    rid: "unsubmitted-tp2".into(),
                                    request_generation: 91,
                                    retirement_nonce: "unsubmitted-tp2:decode".into(),
                                    deadline_unix_ms: u64::try_from(
                                        std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .unwrap()
                                            .as_millis(),
                                    )
                                    .unwrap()
                                        + 20_000,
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
    assert!(
        outcomes[1].is_empty(),
        "only the replica leader publishes its agreed certificate"
    );
    assert_eq!(outcomes[0].len(), 1);
    let proof = outcomes[0][0]
        .not_submitted
        .as_ref()
        .expect("complete all-rank native proof");
    assert_eq!(proof.replica_ranks, vec![0, 1]);
    assert!(proof.remaining.is_zero());
}

#[test]
fn admission_session_seal_remains_available_during_native_drain() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut worker = worker(1, 2, network, &[], 100);
    request_service_drain(&mut worker);
    worker
        .frontend_mut()
        .messages
        .push(EngineRequest::SealAdmission(Box::new(
            ts_wire::AdmissionSealRequest {
                seal_id: "seal-during-drain".into(),
                session: ts_wire::RequestAdmissionSession {
                    rid: "not-admitted-during-drain".into(),
                    request_generation: 17,
                    retirement_nonce: "drained:decode".into(),
                    deadline_unix_ms: u64::try_from(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap()
                            .as_millis(),
                    )
                    .unwrap()
                        + 20_000,
                },
            },
        )));
    worker.round(false).unwrap();
    assert!(worker.frontend_mut().admission_seals[0]
        .not_submitted
        .is_some());
}

#[test]
fn admission_session_seal_blocks_a_real_delayed_peer_description() {
    let (mut source, mut target, network, _) = last_slot_pull();
    let inbox = network.lock().unwrap().inboxes.remove(&2).unwrap();
    let (lease, original): (ts_wire::PreparationLeaseId, TokenizedGenerateReqInput) = inbox
        .iter()
        .find_map(|raw| {
            let frame: serde_json::Value = serde_json::from_slice(raw).unwrap();
            frame["message"].get("Description").map(|description| {
                let lease = serde_json::from_value(description["lease"].clone()).unwrap();
                let encoded: Vec<u8> =
                    serde_json::from_value(description["resume"]["request"].clone()).unwrap();
                let (_, messages) = ts_control::relay::decode(&encoded).unwrap();
                let EngineRequest::Add(original) = messages.into_iter().next().unwrap() else {
                    panic!("real original input")
                };
                (lease, *original)
            })
        })
        .expect("a real pending peer description");
    target
        .frontend_mut()
        .messages
        .push(EngineRequest::SealAdmission(Box::new(
            ts_wire::AdmissionSealRequest {
                seal_id: "seal-before-description".into(),
                session: ts_wire::RequestAdmissionSession {
                    rid: lease.rid.clone(),
                    request_generation: lease.request_generation,
                    retirement_nonce: "never-imported:decode".into(),
                    deadline_unix_ms: original.ready_deadline_unix_ms.unwrap(),
                },
            },
        )));
    target.round(false).unwrap();
    assert!(target.frontend_mut().admission_seals[0]
        .not_submitted
        .is_some());
    network
        .lock()
        .unwrap()
        .inboxes
        .entry(2)
        .or_default()
        .extend(inbox);
    for _ in 0..4 {
        target.round(false).unwrap();
        source.round(false).unwrap();
    }
    let net = network.lock().unwrap();
    assert!(!net.imports_started.iter().any(|id| id.rid == lease.rid));
    assert!(!net.writes.iter().any(|id| id.rid == lease.rid));
}

#[test]
fn admission_session_seal_history_has_an_independent_capacity_bound() {
    let network = Arc::new(Mutex::new(Network::default()));
    let mut source = worker(1, 2, network, &[], 100);
    let deadline = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis(),
    )
    .unwrap()
        + 20_000;
    // The queue holds 64 concurrent control records. Closure history instead
    // holds 128 identities across completed requests until their deadline tail.
    for index in 0..=128 {
        source
            .frontend_mut()
            .messages
            .push(EngineRequest::SealAdmission(Box::new(
                ts_wire::AdmissionSealRequest {
                    seal_id: format!("history-seal-{index}"),
                    session: ts_wire::RequestAdmissionSession {
                        rid: format!("history-{index}"),
                        request_generation: 1,
                        retirement_nonce: format!("history-{index}:decode"),
                        deadline_unix_ms: deadline,
                    },
                },
            )));
        source.round(false).unwrap();
        let reply = source.frontend_mut().admission_seals.last().unwrap();
        if index < 128 {
            let proof = reply
                .not_submitted
                .as_ref()
                .expect("history must not consume concurrent queue capacity");
            assert!(proof.remaining.is_zero());
        } else {
            assert!(reply.not_submitted.is_none());
            assert!(reply.error.is_some());
        }
    }
    // Reaching the independent bound must never evict or reopen an old closure.
    let mut request = disaggregated("history-0", 900, 8, 4);
    request.ready_generation = Some(1);
    request.retirement_nonce = Some("history-0:decode".into());
    request.ready_reply_route = Some("route-history-0".into());
    request.ready_deadline_unix_ms = Some(deadline);
    source
        .frontend_mut()
        .messages
        .push(atomic_request(Box::new(request), "history-late"));
    source.round(false).unwrap();
    assert_ne!(
        source.frontend_mut().admissions.last().unwrap().status,
        "accepted"
    );
}

#[path = "ready_native_bridge.rs"]
mod native_bridge;

#[test]
fn stale_acceptance_cannot_evict_the_current_generation_in_one_native_batch() {
    for reuse_rid in [false, true] {
        let network = Arc::new(Mutex::new(Network {
            max_pending_requests: Some(1),
            ..Network::default()
        }));
        let mut node = worker(1, 2, network, &[1, 2], 100);
        let mut later = node.frontend_mut().messages.pop().unwrap();
        for _ in 0..12 {
            node.round(false).unwrap();
        }
        let old = node
            .frontend_mut()
            .notices
            .iter()
            .find(|n| n.kind == "ExecutorHello" && n.claim.rid == "r1")
            .unwrap()
            .claim
            .clone();
        node.frontend_mut()
            .messages
            .push(EngineRequest::ExecutorAccepted(Box::new(old.clone())));
        for _ in 0..16 {
            node.round(false).unwrap();
        }
        assert!(node
            .frontend_mut()
            .output
            .iter()
            .any(|v| v.rid == old.rid && v.finish_reason.is_some()));
        if reuse_rid {
            let EngineRequest::Add(input) = &mut later else {
                panic!("new native landing")
            };
            input.rid = Some(ts_wire::StrOrList::One(old.rid.clone()));
            input.ready_generation = Some(old.request_generation + 1);
        }
        node.frontend_mut().messages.push(later);
        let rid = if reuse_rid { "r1" } else { "r2" };
        for _ in 0..12 {
            node.round(false).unwrap();
        }
        let live = node
            .frontend_mut()
            .notices
            .iter()
            .rev()
            .find(|n| n.kind == "ExecutorHello" && n.claim.rid == rid)
            .unwrap()
            .claim
            .clone();
        assert_ne!(old, live);
        node.frontend_mut().messages.extend([
            EngineRequest::ExecutorAccepted(Box::new(old)),
            EngineRequest::ExecutorAccepted(Box::new(live.clone())),
            EngineRequest::ExecutorAccepted(Box::new(live.clone())),
        ]);
        for _ in 0..16 {
            node.round(false).unwrap();
        }
        let tokens: Vec<_> = node
            .frontend_mut()
            .output
            .iter()
            .filter(|row| row.ready_output.as_ref().and_then(|v| v.claim.as_ref()) == Some(&live))
            .flat_map(|row| row.output_ids.iter().copied())
            .collect();
        assert_eq!(
            tokens,
            [1001, 1002, 1003],
            "old or duplicate ACK displaced the current generation"
        );
    }
}

#[derive(Clone, Copy)]
enum QueryReplyTiming {
    QueuedBeforeNextRound,
    DuringRetryBackoff,
}

struct DelayedQueryCandidate {
    rid: String,
    request_generation: u64,
    residency_id: u64,
    ready_generation: u64,
    landing_id: String,
    executor_id: String,
}

impl DelayedQueryCandidate {
    fn from_reply(identity: &ControlMessageIdentity) -> Self {
        let ControlOperationIdentity::Offer {
            rid,
            request_generation,
            residency_id,
            ready_generation,
            ..
        } = &identity.operation
        else {
            panic!("query reply must identify its offered request")
        };
        Self {
            rid: rid.clone(),
            request_generation: *request_generation,
            residency_id: *residency_id,
            ready_generation: *ready_generation,
            landing_id: identity.sender.instance.clone(),
            executor_id: identity
                .recipient_instance
                .as_ref()
                .expect("query reply must name its target")
                .clone(),
        }
    }

    fn matches(&self, id: &HandoffId) -> bool {
        id.rid == self.rid
            && id.request_generation == self.request_generation
            && id.residency_id == self.residency_id
            && id.ready_generation == self.ready_generation
            && id.landing_id == self.landing_id
            && id.executor_id == self.executor_id
    }
}

// Exercise real coordinators and schedulers with original reply bytes. Only
// the transport delays their delivery across a busy or empty receiving round.
fn query_write_with_slow_round(
    reply: Option<ts_pd::ready::ControlMessageKind>,
    poll_delay: Duration,
    timing: QueryReplyTiming,
) -> usize {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut cursor = network.lock().unwrap().sent_identities.len();
    let mut delayed_candidate = None;
    while Instant::now() < deadline {
        if !poll_delay.is_zero() {
            network
                .lock()
                .unwrap()
                .control_poll_delay
                .insert(2, poll_delay);
        }
        target.round(false).unwrap();
        if !poll_delay.is_zero() {
            // The peer has not run yet: this is a genuine empty next poll,
            // even though it follows immediately after the delayed send.
            target.round(false).unwrap();
        }
        source.round(false).unwrap();
        let slow_reply_queued = {
            let net = network.lock().unwrap();
            let matching_reply = net.sent_identities[cursor..].iter().find(|identity| {
                identity.sender.port == 1
                    && matches!(
                        (reply, identity.kind),
                        (
                            Some(ts_pd::ready::ControlMessageKind::Available),
                            ts_pd::ready::ControlMessageKind::Available
                        ) | (
                            Some(ts_pd::ready::ControlMessageKind::Description),
                            ts_pd::ready::ControlMessageKind::Description
                        )
                    )
            });
            if delayed_candidate.is_none() {
                delayed_candidate = matching_reply.map(DelayedQueryCandidate::from_reply);
            }
            let queued = matching_reply.is_some();
            cursor = net.sent_identities.len();
            if !net.writes.is_empty() {
                break;
            }
            queued
        };
        if slow_reply_queued {
            let delayed = if matches!(timing, QueryReplyTiming::DuringRetryBackoff) {
                let messages = network.lock().unwrap().inboxes.remove(&2).unwrap();
                // Arm the post-send clock without delivering the response.
                target.round(false).unwrap();
                Some(messages)
            } else {
                None
            };
            thread::sleep(Duration::from_millis(410));
            if let Some(messages) = delayed {
                // Schedule a retry on an empty round, then deliver the valid
                // response before any replacement Probe has actually been sent.
                target.round(false).unwrap();
                network
                    .lock()
                    .unwrap()
                    .inboxes
                    .entry(2)
                    .or_default()
                    .extend(messages);
            }
        } else {
            thread::sleep(Duration::from_millis(2));
        }
    }
    let net = network.lock().unwrap();
    eprintln!(
        "slow control round reply={reply:?} native_writes={}",
        net.writes.len()
    );
    if let Some(candidate) = delayed_candidate {
        assert!(
            net.writes.iter().all(|id| candidate.matches(id)),
            "an unrelated write cannot satisfy the delayed query"
        );
    }
    net.writes.len()
}

#[test]
fn ready_query_queued_available_survives_a_slow_control_round() {
    assert_eq!(
        query_write_with_slow_round(
            Some(ts_pd::ready::ControlMessageKind::Available),
            Duration::ZERO,
            QueryReplyTiming::QueuedBeforeNextRound,
        ),
        1
    );
}

#[test]
fn ready_query_queued_description_survives_a_slow_control_round() {
    assert_eq!(
        query_write_with_slow_round(
            Some(ts_pd::ready::ControlMessageKind::Description),
            Duration::ZERO,
            QueryReplyTiming::QueuedBeforeNextRound,
        ),
        1
    );
}

#[test]
fn ready_query_superseded_description_rejects_a_late_allocation() {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        ..Network::default()
    }));
    let mut source = worker(1, 2, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(2, 1, network.clone(), &[100], 100);
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    let (old_epoch, old_rid) = loop {
        target.round(false).unwrap();
        source.round(false).unwrap();
        let net = network.lock().unwrap();
        if let Some(identity) = net.sent_identities.iter().find(|identity| {
            identity.sender.port == 1
                && matches!(identity.kind, ts_pd::ready::ControlMessageKind::Description)
        }) {
            let ControlOperationIdentity::Offer { epoch, rid, .. } = &identity.operation else {
                panic!("Description must identify its query epoch")
            };
            break (*epoch, rid.clone());
        }
        drop(net);
        assert!(
            Instant::now() < deadline,
            "source must publish a description"
        );
        thread::sleep(Duration::from_millis(2));
    };
    // Unlike a busy control thread, the transport has not delivered this reply.
    let delayed = network.lock().unwrap().inboxes.remove(&2).unwrap();
    // Establish the first shared clock after the Describe was queued.
    target.round(false).unwrap();
    thread::sleep(Duration::from_millis(410));
    target.round(false).unwrap();
    // The safety fence is the actual replacement epoch, not the earlier retry
    // timer. A genuinely unanswered query must still reach this bounded retry.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        target.round(false).unwrap();
        if network
            .lock()
            .unwrap()
            .sent_identities
            .iter()
            .any(|identity| {
                identity.sender.port == 2
                    && matches!(
                        &identity.operation,
                        ControlOperationIdentity::Query { epoch } if *epoch > old_epoch
                    )
            })
        {
            break;
        }
        assert!(Instant::now() < deadline, "unanswered query must retry");
        thread::sleep(Duration::from_millis(2));
    }
    network.lock().unwrap().inboxes.insert(2, delayed);
    target.round(false).unwrap();
    let net = network.lock().unwrap();
    assert!(net.imports_started.is_empty());
    assert!(net.writes.is_empty());
    assert!(net.sent_identities.iter().any(|identity| {
        identity.sender.port == 2
            && matches!(
                identity.kind,
                ts_pd::ready::ControlMessageKind::PreparationReleased
            )
            && matches!(
                &identity.operation,
                ControlOperationIdentity::Preparation { epoch, rid, .. }
                    if *epoch == old_epoch && *rid == old_rid
            )
    }));
}

#[test]
fn ready_query_available_received_during_retry_backoff_remains_valid() {
    assert_eq!(
        query_write_with_slow_round(
            Some(ts_pd::ready::ControlMessageKind::Available),
            Duration::ZERO,
            QueryReplyTiming::DuringRetryBackoff,
        ),
        1
    );
}

#[test]
fn ready_query_description_received_during_retry_backoff_remains_valid() {
    assert_eq!(
        query_write_with_slow_round(
            Some(ts_pd::ready::ControlMessageKind::Description),
            Duration::ZERO,
            QueryReplyTiming::DuringRetryBackoff,
        ),
        1
    );
}

#[test]
fn ready_query_reply_window_starts_after_a_delayed_send() {
    assert_eq!(
        query_write_with_slow_round(
            None,
            Duration::from_millis(410),
            QueryReplyTiming::QueuedBeforeNextRound,
        ),
        1
    );
}

// A two-position scan may contain only self and a retired peer. Such a scan
// must advance the cursor without superseding an outstanding usable reply.
fn query_after_empty_retry_scan(deliver_reply: bool) {
    let network = Arc::new(Mutex::new(Network {
        hold_writes: true,
        deployment: [(1, vec![1]), (2, vec![2]), (3, vec![3])].into(),
        ..Network::default()
    }));
    let mut source = worker(2, 1, network.clone(), &(1..=9).collect::<Vec<_>>(), 100);
    let mut target = worker(1, 2, network.clone(), &[100], 100);
    let mut retiring = worker(3, 1, network.clone(), &[], 100);
    // No bootstrap means no target query can advance the initial cursor.
    let landing = target.frontend_mut().messages.pop().unwrap();
    for _ in 0..15 {
        source.round(false).unwrap();
    }
    request_service_drain(&mut retiring);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !service_drain_acknowledged(&mut retiring) {
        target.round(false).unwrap();
        source.round(false).unwrap();
        retiring.round(false).unwrap();
        assert!(
            Instant::now() < deadline,
            "third peer must retire before probing"
        );
    }
    target.frontend_mut().messages.push(landing);
    let deadline = Instant::now() + Duration::from_secs(2);
    let (old_epoch, candidate) = loop {
        target.round(false).unwrap();
        source.round(false).unwrap();
        let net = network.lock().unwrap();
        if let Some(identity) = net.sent_identities.iter().find(|identity| {
            identity.sender.port == 2
                && matches!(identity.kind, ts_pd::ready::ControlMessageKind::Description)
        }) {
            let ControlOperationIdentity::Offer { epoch, .. } = &identity.operation else {
                panic!("Description must identify its query epoch")
            };
            break (*epoch, DelayedQueryCandidate::from_reply(identity));
        }
        drop(net);
        assert!(
            Instant::now() < deadline,
            "source must publish the initial Description"
        );
        thread::sleep(Duration::from_millis(2));
    };
    let delayed = network.lock().unwrap().inboxes.remove(&1).unwrap();
    target.round(false).unwrap();
    thread::sleep(Duration::from_millis(410));
    target.round(false).unwrap();
    // Initial backoff doubles from 10 to 20 ms, plus at most 30 ms jitter.
    thread::sleep(Duration::from_millis(65));
    let before_scan = network.lock().unwrap().sent_identities.len();
    target.round(false).unwrap();
    assert!(
        network.lock().unwrap().sent_identities[before_scan..]
            .iter()
            .all(|identity| identity.sender.port != 1
                || !matches!(identity.kind, ts_pd::ready::ControlMessageKind::Probe)),
        "the retired-peer/self scan must not actually send a Probe"
    );
    if deliver_reply {
        network.lock().unwrap().inboxes.insert(1, delayed);
        for _ in 0..12 {
            target.round(false).unwrap();
            source.round(false).unwrap();
        }
        let net = network.lock().unwrap();
        assert_eq!(
            net.writes.len(),
            1,
            "empty retry scan discarded a usable reply"
        );
        assert!(net.writes.iter().all(|id| candidate.matches(id)));
    } else {
        // Continuing the cursor must retry immediately on the next round,
        // rather than leaving the empty scan as an unanswered phantom query.
        let before_retry = network.lock().unwrap().sent_identities.len();
        target.round(false).unwrap();
        assert!(
            network.lock().unwrap().sent_identities[before_retry..]
                .iter()
                .any(|identity| identity.sender.port == 1
                    && matches!(&identity.operation,
                    ControlOperationIdentity::Query { epoch } if *epoch > old_epoch)),
            "cursor must continue to a live peer on the next round"
        );
    }
}

#[test]
fn ready_query_empty_retry_scan_preserves_the_live_description() {
    query_after_empty_retry_scan(true);
}

#[test]
fn ready_query_empty_retry_scan_continues_to_a_live_peer() {
    query_after_empty_retry_scan(false);
}

// The GPU substitute controls release and execution timing. Ownership and
// certificates use the real event loop, coordinator and native scheduler.
fn completed_release_probe(cancel: bool) {
    use std::sync::mpsc;
    let release = Gate::closed();
    let waiting = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    let execution_started = Arc::new(AtomicUsize::new(0));
    let (proof_tx, proof_rx) = mpsc::channel();
    let network = Arc::new(Mutex::new(Network {
        release_gate: Some(release.clone()),
        release_waiting: Some(waiting.clone()),
        release_completed: Some(completed.clone()),
        execution_started: Some(execution_started.clone()),
        retired_sender: Some(proof_tx),
        ..Network::default()
    }));
    let (command_tx, command_rx) = mpsc::channel::<Option<bool>>();
    let (round_tx, round_rx) = mpsc::channel();
    let child_network = network.clone();
    let child = thread::spawn(move || {
        let mut worker = worker(1, 2, child_network, &[1, 2], 100);
        for message in &mut worker.frontend_mut().messages {
            if let EngineRequest::Add(request) = message {
                match &request.rid {
                    Some(ts_wire::StrOrList::One(rid)) if rid == "r1" => {
                        request.retirement_nonce = Some("completed-release:decode".into());
                        request.sampling_params.max_new_tokens =
                            Some(if cancel { 2000 } else { 4 });
                    }
                    Some(ts_wire::StrOrList::One(rid)) if rid == "r2" => {
                        request.sampling_params.max_new_tokens = Some(2000);
                    }
                    _ => panic!("unexpected request identity"),
                }
            }
        }
        let mut accepted = std::collections::HashSet::new();
        while let Some(cancel_now) = command_rx.recv().unwrap() {
            let claims: Vec<_> = worker
                .frontend_mut()
                .notices
                .iter()
                .filter(|n| n.kind == "ExecutorHello")
                .map(|n| n.claim.clone())
                .collect();
            for claim in &claims {
                if accepted.insert(claim.claim_id.clone()) {
                    worker
                        .frontend_mut()
                        .messages
                        .push(EngineRequest::ExecutorAccepted(Box::new(claim.clone())));
                }
            }
            if cancel_now {
                let claim = claims.iter().find(|c| c.rid == "r1").unwrap().clone();
                worker
                    .frontend_mut()
                    .messages
                    .push(EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
                        rid: claim.rid.clone(),
                        request_generation: claim.request_generation,
                        claim: Some(claim),
                    })));
            }
            worker.round(false).unwrap();
            let generated: usize = worker
                .frontend_mut()
                .output
                .iter()
                .filter(|o| o.rid == "r1")
                .map(|o| o.output_ids.len())
                .sum();
            round_tx.send(generated).unwrap();
        }
        (
            worker.frontend_mut().retired.clone(),
            worker.frontend_mut().output.clone(),
        )
    });
    // These guards also release test threads on an assertion unwind.
    struct OpenOnDrop(Arc<Gate>);
    impl Drop for OpenOnDrop {
        fn drop(&mut self) {
            self.0.open();
        }
    }
    let _open = OpenOnDrop(release.clone());
    let mut cancelled = false;
    for _ in 0..100 {
        command_tx.send(Some(false)).unwrap();
        let tokens = round_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        if cancel && tokens >= 2 && !cancelled {
            command_tx.send(Some(true)).unwrap();
            round_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            cancelled = true;
        }
        if waiting.load(Ordering::SeqCst) > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        waiting.load(Ordering::SeqCst) > 0,
        "old request never entered actual async release"
    );
    assert!(
        proof_rx.try_recv().is_err(),
        "proof preceded the held actual cleanup"
    );
    let (plans, released) = {
        let net = network.lock().unwrap();
        (net.plans[&1].clone(), net.releases[&1].clone())
    };
    release.open();
    let until = Instant::now() + Duration::from_secs(5);
    while completed.load(Ordering::Acquire) == 0 {
        assert!(Instant::now() < until, "release worker did not finish");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(released.lock().unwrap().iter().any(|(rid, _)| rid == "r1"));
    let completed_plan_count = plans.lock().unwrap().len();
    let previous_execution = execution_started.load(Ordering::Acquire);
    let blocked_gpu = plans.lock().unwrap();
    command_tx.send(Some(false)).unwrap();
    let until = Instant::now() + Duration::from_secs(5);
    while execution_started.load(Ordering::Acquire) == previous_execution {
        assert!(Instant::now() < until, "unrelated forward was not entered");
        thread::yield_now();
    }
    let prompt_proof = proof_rx.try_recv();
    let before_unrelated_forward = prompt_proof.is_ok();
    drop(blocked_gpu);
    round_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let proof =
        prompt_proof.unwrap_or_else(|_| proof_rx.recv_timeout(Duration::from_secs(5)).unwrap());
    for _ in 0..4 {
        command_tx.send(Some(false)).unwrap();
        round_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    command_tx.send(None).unwrap();
    let (proofs, outputs) = child.join().unwrap();
    assert!(proof.is_valid());
    assert_eq!(proof.rid, "r1");
    assert_eq!(proof.replica_ranks, vec![0]);
    assert_eq!(
        proof.outcome,
        if cancel { "cancelled" } else { "completed" }
    );
    assert_eq!(proofs.iter().filter(|r| r.rid == "r1").count(), 1);
    assert!(plans
        .lock()
        .unwrap()
        .iter()
        .skip(completed_plan_count)
        .all(|(_, rids, _)| rids.iter().all(|rid| rid != "r1")));
    if !cancel {
        assert!(outputs
            .iter()
            .any(|o| o.rid == "r1" && o.finish_reason.is_some()));
    }
    assert!(
        before_unrelated_forward,
        "completed cleanup waited behind an unrelated forward"
    );
}

#[test]
fn completed_release_does_not_wait_for_an_unrelated_forward() {
    completed_release_probe(false);
}

#[test]
fn cancelled_release_does_not_wait_for_an_unrelated_forward() {
    completed_release_probe(true);
}
