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

//! Connect worker retirement through real peers, bootstrap HTTP and control sockets.

use super::*;
use crate::{
    net::Sockets,
    tests_support::{captured, transfer_labeled_samples, transfer_sample, NativeLibrary},
    BootstrapServer, PeerConfig, Registry,
};
use ts_collective::Listener;

fn setup(
    native: &NativeLibrary,
    heartbeat_interval: Duration,
    waiting_timeout: Duration,
) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    setup_with_retirement_timeout(native, heartbeat_interval, waiting_timeout, None, "rdma")
}

fn setup_with_retirement_timeout(
    native: &NativeLibrary,
    heartbeat_interval: Duration,
    waiting_timeout: Duration,
    retirement_timeout: Option<Duration>,
    protocol: &str,
) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    setup_with(
        native,
        heartbeat_interval,
        waiting_timeout,
        None,
        Vec::new(),
        retirement_timeout,
        protocol,
    )
}

fn setup_with_metrics(
    native: &NativeLibrary,
    heartbeat_interval: Duration,
    waiting_timeout: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    setup_with(
        native,
        heartbeat_interval,
        waiting_timeout,
        metrics,
        Vec::new(),
        None,
        "rdma",
    )
}

fn setup_with_regions(
    native: &NativeLibrary,
    heartbeat_interval: Duration,
    waiting_timeout: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    regions: Vec<(usize, usize)>,
) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    setup_with(
        native,
        heartbeat_interval,
        waiting_timeout,
        metrics,
        regions,
        None,
        "rdma",
    )
}

fn setup_with(
    native: &NativeLibrary,
    heartbeat_interval: Duration,
    waiting_timeout: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
    regions: Vec<(usize, usize)>,
    retirement_timeout: Option<Duration>,
    protocol: &str,
) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    let (peer, outbox) = DecodePeer::start(DecodeConfig {
        peer: PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: protocol.to_owned(),
            ib_device: String::new(),
            regions,
            engine_rank: 0,
            metrics,
        },
        arena_base: 0x1000,
        layout: crate::layout::contract::tests::wire().into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout,
        pinned_timeout: waiting_timeout + Duration::from_secs(60),
        retirement_timeout,
        heartbeat_interval,
        heartbeat_max_failures: 2,
    })
    .unwrap();
    let listener = Listener::bind("127.0.0.1").unwrap();
    let address = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[address], Duration::from_secs(2)).unwrap();
    (peer, outbox, mesh, Group::new(0, vec![0], 0).unwrap())
}

/// A cancellation during a frozen round starts its drain, so the pinned
/// diagnostics bound it without waiting for the loop to resume.
#[test]
fn a_cancellation_during_a_frozen_round_starts_its_drain() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: Instant::now(),
            noticed: None,
            local: TransferPoll::Bootstrapped,
            concluded: None,
            draining: None,
        },
    );
    {
        let mut state = peer.shared.state();
        // A real accepted room: tracked, admitted, one unacknowledged target.
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapped);
        state.admissions.insert(room, 0);
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: false,
            }]),
        );
    }
    peer.cancel("r");
    let since = peer.receivers["r"]
        .draining
        .as_ref()
        .expect("the cancellation starts a drain")
        .since;
    assert!(since.elapsed() < Duration::from_secs(5));
    // Past the pinned bound the frozen-round diagnostics count it.
    assert_eq!(
        peer.check_pinned(Instant::now() + peer.pinned_timeout + Duration::from_secs(1)),
        1
    );
}

/// A poll that first sees an already-recorded failure keeps the later of the
/// failure and the cancellation it sends for the drain's clock, not the
/// round's instant.
#[test]
fn a_poll_gives_the_cancellation_its_window_for_a_new_drain() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: Instant::now(),
            noticed: None,
            local: TransferPoll::Bootstrapped,
            concluded: Some(TransferPoll::Failed),
            draining: None,
        },
    );
    peer.order.push("r".to_owned());
    let failed_at = {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapped);
        state.admissions.insert(room, 0);
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: false,
            }]),
        );
        state.fail(room, "the remote prefill reported a failure");
        *state.failed_since.get(&room).expect("a failure time")
    };
    let _ = peer.poll(&mut mesh, &group).unwrap();
    let since = peer.receivers["r"]
        .draining
        .as_ref()
        .expect("the poll starts the drain")
        .since;
    let sent = peer.shared.state().cancellations[&room]
        .sent
        .expect("the poll sends the cancellation");
    assert_eq!(since, sent);
    assert!(since >= failed_at);
}

/// A local cancellation after a recorded failure gives the cancellation its
/// own window: the drain starts at the later of the failure and the send.
#[test]
fn a_cancel_starts_the_drain_at_its_send() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: Instant::now(),
            noticed: None,
            local: TransferPoll::Bootstrapped,
            concluded: None,
            draining: None,
        },
    );
    let failed_at = {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapped);
        state.fail(room, "the remote prefill reported a failure");
        *state.failed_since.get(&room).expect("a failure time")
    };
    peer.cancel("r");
    let since = peer.receivers["r"]
        .draining
        .as_ref()
        .expect("the cancellation starts a drain")
        .since;
    let sent = peer.shared.state().cancellations[&room]
        .sent
        .expect("the cancellation is sent");
    assert_eq!(since, sent);
    assert!(since >= failed_at);
}

/// A failure the status thread records while the loop is paused has no poll
/// to start its drain; the observational round sends its cancellation and
/// adopts it at the later of the failure and that send.
#[test]
fn a_failure_while_paused_starts_its_drain_on_observe() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: Instant::now(),
            noticed: None,
            local: TransferPoll::Bootstrapped,
            concluded: None,
            draining: None,
        },
    );
    let failed_at = {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapped);
        // An admitted room with one target: its pages need a fence.
        state.admissions.insert(room, 0);
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: true,
            }]),
        );
        state.fail(room, "the remote prefill reported a failure");
        *state.failed_since.get(&room).expect("a failure time")
    };
    peer.observe();
    let drain = peer.receivers["r"]
        .draining
        .as_ref()
        .expect("the observational round starts the drain");
    let sent = peer.shared.state().cancellations[&room]
        .sent
        .expect("the observational round sends the cancellation");
    assert_eq!(drain.since, sent);
    assert!(drain.since >= failed_at);
    // The cancellation the room owes was sent, so the clock is real.
    assert!(peer.shared.state().cancellations.contains_key(&room));
    assert_eq!(
        peer.check_pinned(Instant::now() + peer.pinned_timeout + Duration::from_secs(1)),
        1
    );
}

/// A frozen round retransmits the cancellation of a room that is already
/// draining: the polling round that would otherwise retry it does not run, so
/// one refused enqueue must not strand the acknowledgment.
#[test]
fn a_paused_draining_room_retransmits_its_cancellation() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    let now = Instant::now();
    let first_attempt = now - Duration::from_secs(30);
    // A real target that receives the retransmitted frame.
    let (frames, received) = mpsc::channel();
    let listener = Sockets::start_at("127.0.0.1", 0, frames).unwrap();
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: first_attempt,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since: first_attempt,
            }),
        },
    );
    {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Failed);
        // The route attached but the room never admitted pages: it is
        // retired for page safety and still owes its Prefill rank the
        // cancellation.
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: listener.port(),
                is_dummy: true,
            }]),
        );
        state.fail(room, "the remote prefill reported a failure");
        state.cancellations.insert(
            room,
            Cancellation {
                cache_id: "cache".to_owned(),
                sent: Some(first_attempt),
                resent_at: Some(first_attempt),
                ..Cancellation::default()
            },
        );
    }
    peer.advance_recovery(now);
    // The retransmission reaches the target, not just the attempt marker.
    let frames = received
        .recv_timeout(Duration::from_secs(5))
        .expect("the retransmitted cancellation frame");
    assert!(crate::wire::is_cancellation(&frames), "{frames:?}");
    let cancellation = &peer.shared.state().cancellations[&room];
    // The first attempt keeps the drain's window; only the send is retried.
    assert_eq!(cancellation.sent, Some(first_attempt));
    assert!(
        cancellation.resent_at.expect("a retransmission") > first_attempt,
        "the paused round must retransmit the cancellation"
    );
    assert_eq!(
        peer.receivers["r"].draining.as_ref().unwrap().since,
        first_attempt
    );
}

/// A wake's restore replaces the cache identity a revocation fences against,
/// so it is refused while recovery still owns the cache.
#[test]
fn a_restore_is_refused_while_recovery_owns_the_cache() {
    let native = NativeLibrary::new();
    let (peer, outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    peer.shared.state().revoking = true;
    assert!(outbox.restore_registration().is_err());
    {
        let mut state = peer.shared.state();
        state.revoking = false;
        state.tracked.insert(7);
    }
    let error = outbox.restore_registration().unwrap_err();
    assert!(error.contains("KV receives are in flight"), "{error}");
    // A wake installs an engine that can fence again: the old engine's
    // failure and cooldown do not survive it.
    {
        let mut state = peer.shared.state();
        state.tracked.clear();
        state.revocation_start_failed = true;
        state.revocation_not_before = Some(Instant::now() + Duration::from_secs(600));
    }
    outbox.restore_registration().unwrap();
    let state = peer.shared.state();
    assert!(!state.revocation_start_failed);
    assert!(state.revocation_not_before.is_none());
}

/// A frozen round starts the revocation a pinned room is owed, not just the
/// diagnostics: recovery state advances even when the data-plane poll does not.
#[test]
fn a_frozen_round_starts_a_due_revocation() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    // The revocation's fresh engine cannot start, so the attempt ends with a
    // recorded start failure instead of running a fence.
    native.fail_creates();
    let room = 11;
    let since = Instant::now() - Duration::from_secs(600);
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: since,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since,
            }),
        },
    );
    {
        let mut state = peer.shared.state();
        let cache = state.cache_id.clone();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Failed);
        state.admissions.insert(room, 0);
        state.attached_caches.insert(room, cache);
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: false,
            }]),
        );
        state.cancellations.insert(
            room,
            Cancellation {
                cache_id: "cache".to_owned(),
                sent: Some(since),
                ..Cancellation::default()
            },
        );
    }
    peer.observe();
    until(|| peer.shared.state().revocation_start_failed);
}

/// A failure recorded while paused for a room that never named pages retires
/// with its cancellation instead of being counted as pinned.
#[test]
fn a_paused_failure_before_admission_is_not_pinned() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 11;
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: Instant::now(),
            noticed: None,
            local: TransferPoll::Bootstrapped,
            concluded: None,
            draining: None,
        },
    );
    {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Bootstrapped);
        state.fail(room, "the remote prefill reported a failure");
    }
    peer.observe();
    assert!(peer.shared.state().cancellations.contains_key(&room));
    // Nothing named these pages, so the cancellation retires the room at once
    // and it needs no drain to wait on.
    assert!(peer.shared.state().cancellation_retired(room));
    assert!(
        peer.receivers["r"].draining.is_none(),
        "a retired room needs no drain"
    );
    assert_eq!(
        peer.check_pinned(Instant::now() + peer.pinned_timeout + Duration::from_secs(1)),
        0
    );
}

/// The pinned bound must exceed the waiting bound on a transport whose
/// deregistration fences writes; the peer rejects a smaller value.
#[test]
fn an_rdma_pinned_bound_must_exceed_the_waiting_bound() {
    let native = NativeLibrary::new();
    let config = DecodeConfig {
        peer: PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: Vec::new(),
            engine_rank: 0,
            metrics: None,
        },
        arena_base: 0x1000,
        layout: crate::layout::contract::tests::wire().into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout: Duration::from_secs(60),
        pinned_timeout: Duration::from_secs(60),
        retirement_timeout: None,
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_max_failures: 2,
    };
    assert!(matches!(
        DecodePeer::start(config),
        Err(crate::StartError::Config(_))
    ));
}

fn bootstrap(port: u16, room: u64) -> BootstrapInfo {
    BootstrapInfo {
        host: "127.0.0.1".to_owned(),
        port,
        room,
    }
}

fn until(mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while !ready() {
        assert!(Instant::now() < deadline, "connect worker did not settle");
        thread::sleep(Duration::from_millis(5));
    }
}

fn event(peer: &mut DecodePeer, mesh: &mut Mesh, group: &Group, expected: PdEvent) {
    until(|| peer.poll(mesh, group).unwrap().contains(&expected));
}

/// A Prefill control socket that answers each registration, at the endpoint
/// it names, with the messages `answer` builds from its id and cache
/// identity; everything it receives is passed on to the returned receiver.
fn answering_prefill(
    answer: impl Fn(u64, &str) -> Vec<Vec<bytes::Bytes>> + Send + 'static,
) -> (Arc<Sockets>, mpsc::Receiver<Vec<bytes::Bytes>>) {
    let (incoming, arriving) = mpsc::channel::<Vec<bytes::Bytes>>();
    let (forward, received) = mpsc::channel();
    let sockets = Arc::new(Sockets::start("127.0.0.1", incoming).unwrap());
    // Weak: the thread ends once the test drops the socket.
    let replies = Arc::downgrade(&sockets);
    thread::spawn(move || {
        while let Ok(frames) = arriving.recv() {
            let Some(replies) = replies.upgrade() else {
                return;
            };
            if let (true, Ok(Some(id)), Ok((endpoint, port, cache_id))) = (
                wire::is_registration(&frames),
                wire::registration_id(&frames),
                wire::registration_route(&frames),
            ) {
                for reply in answer(id, &cache_id) {
                    let _ = replies.send(&endpoint, port, reply);
                }
            }
            let _ = forward.send(frames);
        }
    });
    (sockets, received)
}

/// A bootstrap server whose single Prefill rank listens at `port`, with its
/// decode allocation policy if it states one.
fn bootstrap_to(port: u16, policy: Option<&str>) -> BootstrapServer {
    let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
    let mut registration = serde_json::json!({
        "role": "Prefill", "world_size": 1, "dp_size": 1, "pp_size": 1,
        "rank_ip": "127.0.0.1", "rank_port": port, "engine_rank": 0,
        "cache_layout": crate::layout::contract::tests::wire(),
        "cache_fields_by_stage": [["layer.0.kv", "layer.1.state"]]
    });
    if let Some(policy) = policy {
        registration["decode_allocation_policy"] = policy.into();
    }
    http::put_json(
        &format!("http://127.0.0.1:{}/route", server.port()),
        &registration,
        Duration::from_secs(2),
    )
    .unwrap();
    server
}

/// Acknowledge a registration as Prefill rank 0.
fn acknowledge(id: u64, cache_id: &str) -> Vec<Vec<bytes::Bytes>> {
    vec![wire::registration_ack_frames(id, cache_id, 0)]
}

/// Poll until `rid` stopped, within `wait`; returns every event seen.
fn until_stopped(
    peer: &mut DecodePeer,
    mesh: &mut Mesh,
    group: &Group,
    rid: &str,
    wait: Duration,
) -> Vec<PdEvent> {
    let deadline = Instant::now() + wait;
    let mut events = Vec::new();
    while !events.contains(&PdEvent::Stopped(rid.to_owned())) {
        assert!(Instant::now() < deadline, "{rid} did not stop: {events:?}");
        events.extend(peer.poll(mesh, group).unwrap());
        thread::sleep(Duration::from_millis(5));
    }
    events
}

#[test]
fn lost_routes_release_workers_on_idle_polls_and_recreate_them_on_demand() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    // Each worker owns a Shared reference; returning to this count proves
    // that it exited, rather than merely losing the map's sender.
    let owners = Arc::strong_count(&peer.shared);
    let (sink, _received) = answering_prefill(acknowledge);
    for endpoint in 0..4 {
        let server = bootstrap_to(sink.port(), None);
        for attempt in 0..2 {
            let rid = format!("request-{endpoint}-{attempt}");
            let info = bootstrap(server.port(), endpoint * 2 + attempt);
            peer.register(&rid, &info).unwrap();
            event(
                &mut peer,
                &mut mesh,
                &group,
                PdEvent::Bootstrapped(rid.clone()),
            );
            peer.cancel(&rid);
            event(&mut peer, &mut mesh, &group, PdEvent::Stopped(rid));
            assert!(!peer.has_in_flight());
            // Exercise the same route invalidation used by the heartbeat,
            // including loss when no request remains to drive the poll loop.
            peer.shared
                .lose_node(&crate::net::join_host_port(&info.host, info.port));
            assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
            assert!(peer.connect.is_empty());
            until(|| Arc::strong_count(&peer.shared) == owners);
        }
    }
}

#[test]
fn pending_first_lookup_keeps_one_worker_and_cancellation_reaps_it() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let owners = Arc::strong_count(&peer.shared);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    peer.register("first", &bootstrap(port, 1)).unwrap();
    let mut held = None;
    until(|| match listener.accept() {
        Ok((stream, _)) => {
            held = Some(stream);
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(error) => panic!("accept: {error}"),
    });
    assert!(peer.shared.state().routes.is_empty());
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    peer.register("second", &bootstrap(port, 2)).unwrap();
    assert_eq!(Arc::strong_count(&peer.shared), owners + 1);
    assert_eq!(peer.connect.len(), 1);
    for rid in ["first", "second"] {
        peer.cancel(rid);
    }
    let events = peer.poll(&mut mesh, &group).unwrap();
    for rid in ["first", "second"] {
        assert!(events.contains(&PdEvent::Stopped(rid.to_owned())));
    }
    assert!(peer.connect.is_empty());
    // End the in-flight HTTP call. Its queued cancelled request must not
    // start another lookup before the worker exits.
    drop(held);
    until(|| Arc::strong_count(&peer.shared) == owners);
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
    );
}

#[test]
fn failed_first_lookups_do_not_leave_workers_behind() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let owners = Arc::strong_count(&peer.shared);
    for room in 0..4 {
        // An empty registry cannot supply a route, so each real HTTP lookup fails.
        let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
        let rid = format!("failed-{room}");
        peer.register(&rid, &bootstrap(server.port(), room))
            .unwrap();
        event(&mut peer, &mut mesh, &group, PdEvent::Stopped(rid));
        assert!(peer.shared.state().routes.is_empty());
        assert!(peer.connect.is_empty());
        until(|| Arc::strong_count(&peer.shared) == owners);
    }
}

/// A Prefill node's control socket, acknowledging every registration, with
/// what a Decode rank sends it, and the bootstrap server its rank registered
/// at, with its decode allocation policy if it states one.
fn prefill_node(
    policy: Option<&str>,
) -> (
    Arc<Sockets>,
    mpsc::Receiver<Vec<bytes::Bytes>>,
    BootstrapServer,
) {
    let (socket, received) = answering_prefill(acknowledge);
    let server = bootstrap_to(socket.port(), policy);
    (socket, received, server)
}

#[test]
fn an_announced_room_is_admitted_by_its_notice_and_repeats_its_announcement_until_then() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_millis(100), Duration::from_secs(60));
    let (prefill, received, server) = prefill_node(Some("deferred"));
    peer.register("r", &bootstrap(server.port(), 5)).unwrap();
    // Connected, the room is announced, again with every heartbeat, and the
    // scheduler does not see the request.
    let mut announcements = 0;
    while announcements < 3 {
        let frames = received
            .recv_timeout(Duration::from_secs(3))
            .expect("an announcement");
        if wire::is_announce(&frames) {
            assert_eq!(wire::announce_route(&frames).unwrap(), (5, peer.cache_id()));
            announcements += 1;
        }
        assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    }
    // The Prefill rank holds every page of the prompt.
    prefill
        .send(
            "127.0.0.1",
            peer.port(),
            StatusMessage::bare(5, TransferPoll::Bootstrapped, 0).to_frames(),
        )
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("r".to_owned()),
    );
    // Answered: the announcements stop.
    thread::sleep(Duration::from_millis(150));
    while received.try_recv().is_ok() {}
    thread::sleep(Duration::from_millis(400));
    assert!(received.try_recv().is_err());

    // A Prefill node that states no policy allocates early: its room is
    // admitted once connected and never announced.
    let (_early, early_received, early_server) = prefill_node(None);
    peer.register("early", &bootstrap(early_server.port(), 6))
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("early".to_owned()),
    );
    thread::sleep(Duration::from_millis(300));
    assert!(early_received
        .try_iter()
        .all(|frames: Vec<bytes::Bytes>| !wire::is_announce(&frames)));
}

#[test]
fn an_announced_room_times_out_from_registration_and_again_from_its_notice() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_millis(600));
    let (prefill, _received, server) = prefill_node(Some("deferred"));
    // Never noticed: its Prefill node is gone, lost the request, or never
    // held its pages.
    let registered = Instant::now();
    peer.register("lost", &bootstrap(server.port(), 6)).unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("lost".to_owned()),
    );
    assert!(registered.elapsed() >= Duration::from_millis(550));

    // Noticed late, and never allocated here: the wait restarted at the
    // notice.
    peer.register("noticed", &bootstrap(server.port(), 7))
        .unwrap();
    thread::sleep(Duration::from_millis(350));
    prefill
        .send(
            "127.0.0.1",
            peer.port(),
            StatusMessage::bare(7, TransferPoll::Bootstrapped, 0).to_frames(),
        )
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("noticed".to_owned()),
    );
    let noticed = Instant::now();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("noticed".to_owned()),
    );
    assert!(noticed.elapsed() >= Duration::from_millis(550));
}

#[test]
fn every_noticed_request_is_shown_to_the_scheduler() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (_prefill, _received, server) = prefill_node(Some("deferred"));
    // Twelve requests arrive and connect; the scheduler sees none of them
    // before its notice.
    let mut shown = Vec::new();
    for room in 0..12 {
        peer.register(&format!("r{room}"), &bootstrap(server.port(), room))
            .unwrap();
    }
    until(|| {
        shown.extend(peer.poll(&mut mesh, &group).unwrap());
        let state = peer.shared.state();
        (0..12).all(|room| state.rooms.get(room) == Some(TransferPoll::Bootstrapped))
    });
    assert_eq!(shown, []);
    // Their notices arrive: the scheduler sees every one, whatever it has
    // allocated, and chooses among them.
    for room in 0..12 {
        peer.shared
            .state()
            .apply(StatusMessage::bare(room, TransferPoll::Bootstrapped, 0));
    }
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        (0..12)
            .map(|room| PdEvent::Bootstrapped(format!("r{room}")))
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_heartbeat_repeats_a_bounded_number_of_announcements_and_covers_every_room_in_turn() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (incoming, received) = mpsc::channel();
    let prefill = Sockets::start("127.0.0.1", incoming).unwrap();
    // 300 connected rooms wait for the notice of one Prefill rank.
    {
        let mut state = peer.shared.state();
        let targets = Arc::new(vec![Target {
            rank: 0,
            host: "127.0.0.1".to_owned(),
            port: prefill.port(),
            is_dummy: false,
        }]);
        for room in 0..300 {
            state.tracked.insert(room);
            state.announced.insert(room);
            state.expected.insert(room, BTreeSet::from([0]));
            state.targets.insert(room, targets.clone());
        }
    }
    let announced = |count: usize| -> BTreeSet<u64> {
        (0..count)
            .map(|_| {
                let frames: Vec<bytes::Bytes> = received
                    .recv_timeout(Duration::from_secs(3))
                    .expect("an announcement");
                wire::announce_route(&frames).unwrap().0
            })
            .collect()
    };
    // One beat reaches as many rooms as the burst allows and says where it
    // stopped.
    assert_eq!(peer.shared.announce_waiting(0), 256);
    assert_eq!(announced(256), (0..256).collect());
    assert!(received.recv_timeout(Duration::from_millis(200)).is_err());
    // The next beat starts there and wraps around.
    assert_eq!(peer.shared.announce_waiting(256), 212);
    assert_eq!(announced(256), (256..300).chain(0..212).collect());
    assert!(received.recv_timeout(Duration::from_millis(200)).is_err());
    // A room whose notice arrived is announced no more.
    for room in 0..299 {
        peer.shared
            .state()
            .apply(StatusMessage::bare(room, TransferPoll::Bootstrapped, 0));
    }
    assert_eq!(peer.shared.announce_waiting(212), 0);
    assert_eq!(announced(1), BTreeSet::from([299]));
}

#[test]
fn replies_for_another_cache_id_or_rank_do_not_settle_a_registration() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (prefill, _received) = answering_prefill(|id, cache_id| {
        vec![
            wire::registration_ack_frames(id, "another-cache", 0),
            wire::registration_ack_frames(id + 1, cache_id, 0),
            wire::registration_ack_frames(id, cache_id, 1),
            wire::registration_reject_frames(id, "another-cache", 0, "stale"),
            wire::registration_reject_frames(id, cache_id, 1, "not a target"),
        ]
    });
    let server = bootstrap_to(prefill.port(), None);
    let started = Instant::now();
    peer.register("stray", &bootstrap(server.port(), 1))
        .unwrap();
    let events = until_stopped(
        &mut peer,
        &mut mesh,
        &group,
        "stray",
        REGISTRATION_TIMEOUT + Duration::from_secs(5),
    );
    // Only the deadline ended it: no stray reply settled it either way.
    assert!(started.elapsed() >= REGISTRATION_TIMEOUT);
    assert!(!events.contains(&PdEvent::Bootstrapped("stray".to_owned())));
    assert!(peer.shared.state().connections.is_empty());
}

#[test]
fn a_rejected_registration_fails_its_room_at_once() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (prefill, _received) = answering_prefill(|id, cache_id| {
        vec![wire::registration_reject_frames(
            id,
            cache_id,
            0,
            "incompatible layout",
        )]
    });
    let server = bootstrap_to(prefill.port(), None);
    peer.register("rejected", &bootstrap(server.port(), 1))
        .unwrap();
    let events = until_stopped(
        &mut peer,
        &mut mesh,
        &group,
        "rejected",
        REGISTRATION_TIMEOUT / 2,
    );
    assert!(!events.contains(&PdEvent::Bootstrapped("rejected".to_owned())));
    assert!(peer.shared.state().connections.is_empty());
}

#[test]
fn a_full_control_queue_delays_a_registration_instead_of_failing_its_room() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (prefill, _received) = answering_prefill(acknowledge);
    // A relay in front of the Prefill socket leaves its first connection
    // silent, so the queue behind it fills until the connect deadline drops
    // that connection with its backlog; later connections are relayed.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let relay = listener.local_addr().unwrap().port();
    let target = prefill.port();
    thread::spawn(move || {
        let mut silent = Vec::new();
        for (index, client) in listener.incoming().enumerate() {
            let Ok(client) = client else { return };
            if index == 0 {
                silent.push(client);
                continue;
            }
            let server = std::net::TcpStream::connect(("127.0.0.1", target)).unwrap();
            for (mut from, mut to) in [
                (client.try_clone().unwrap(), server.try_clone().unwrap()),
                (server, client),
            ] {
                thread::spawn(move || {
                    let _ = std::io::copy(&mut from, &mut to);
                    let _ = to.shutdown(std::net::Shutdown::Write);
                });
            }
        }
    });
    let mut queued = 0;
    while peer
        .shared
        .transport
        .sockets
        .send("127.0.0.1", relay, vec![crate::net::ascii(queued)])
        .is_ok()
    {
        queued += 1;
        assert!(queued <= 4096, "the control queue never filled");
    }
    let server = bootstrap_to(relay, None);
    peer.register("queued", &bootstrap(server.port(), 1))
        .unwrap();
    let deadline = Instant::now() + REGISTRATION_TIMEOUT;
    let mut events = Vec::new();
    while !events.contains(&PdEvent::Bootstrapped("queued".to_owned())) {
        assert!(Instant::now() < deadline, "not connected: {events:?}");
        events.extend(peer.poll(&mut mesh, &group).unwrap());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(events, [PdEvent::Bootstrapped("queued".to_owned())]);
}

#[test]
fn announcements_after_a_revocation_name_the_cache_their_room_registered() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (_prefill, received, server) = prefill_node(Some("deferred"));
    let registered = peer.cache_id();
    peer.register("r", &bootstrap(server.port(), 5)).unwrap();
    let announced = |received: &mpsc::Receiver<Vec<bytes::Bytes>>| loop {
        let frames = received
            .recv_timeout(Duration::from_secs(3))
            .expect("an announcement");
        if wire::is_announce(&frames) {
            break wire::announce_route(&frames).unwrap();
        }
    };
    assert_eq!(announced(&received), (5, registered.clone()));
    // A revocation replaces the transfer engine and the cache identity while
    // the room still waits for its notice.
    peer.shared.state().revoking = true;
    let mut revocation = Revocation {
        shared: peer.shared.clone(),
        retry_at: Instant::now(),
        ended: false,
        replaced_cache_id: None,
    };
    peer.shared.revoke(&mut revocation);
    drop(revocation);
    assert_ne!(peer.cache_id(), registered);
    while received.try_recv().is_ok() {}
    // Prefill knows only the identity the room's route registered.
    peer.shared.announce_waiting(0);
    assert_eq!(announced(&received), (5, registered));
}

#[test]
fn revocation_outcomes_are_logged_as_events() {
    use std::{io::Read, os::unix::net::UnixStream};

    let native = NativeLibrary::new();
    let cache = [0u8; 64];
    let (peer, outbox) = DecodePeer::start(DecodeConfig {
        peer: PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: vec![(cache.as_ptr() as usize, cache.len())],
            engine_rank: 3,
            metrics: None,
        },
        arena_base: cache.as_ptr() as u64,
        layout: crate::layout::contract::tests::wire().into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout: Duration::from_secs(60),
        pinned_timeout: Duration::from_secs(120),
        retirement_timeout: None,
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_max_failures: 2,
    })
    .unwrap();
    // Driven on this thread, where the subscriber below listens.
    let revoke = |peer: &DecodePeer| {
        peer.shared.state().revoking = true;
        let mut revocation = Revocation {
            shared: peer.shared.clone(),
            retry_at: Instant::now(),
            ended: false,
            replaced_cache_id: None,
        };
        peer.shared.revoke(&mut revocation);
    };
    let (writer, mut reader) = UnixStream::pair().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(move || writer.try_clone().unwrap())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        revoke(&peer);
        native.fail_unregistrations();
        revoke(&peer);
        let refused = outbox.release_registration().unwrap_err();
        assert!(refused.contains("kept it registered"), "{refused}");
    });
    let mut logs = String::new();
    reader.read_to_string(&mut logs).unwrap();
    let line = |event: &str| {
        logs.lines()
            .find(|line| line.contains(event))
            .unwrap_or_else(|| panic!("{event} missing from:\n{logs}"))
            .to_owned()
    };
    assert!(line("event=ts_decode_revocation_fenced").contains("rank=3"));
    let unfenced = line("event=ts_decode_revocation_unfenced");
    assert!(
        unfenced.contains("ERROR") && unfenced.contains("failed to deregister 1"),
        "{unfenced}"
    );
    assert!(line("event=ts_decode_release_refused_unfenced").contains("ERROR"));
}

#[test]
fn a_revocation_marks_its_rooms_as_it_ends() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    // A room whose manifest named the engine about to be replaced.
    {
        let mut state = peer.shared.state();
        let cache_id = state.cache_id.clone();
        state.tracked.insert(7);
        state.attached_caches.insert(7, cache_id);
        state.admissions.insert(7, 0);
        state.revoking = true;
    }
    let mut revocation = Revocation {
        shared: peer.shared.clone(),
        retry_at: Instant::now(),
        ended: false,
        replaced_cache_id: None,
    };
    peer.shared.revoke(&mut revocation);
    {
        let state = peer.shared.state();
        assert!(state.revoked.contains(&7) && !state.revoking);
    }
    // The room retires, through acknowledgments, before the guard drops:
    // nothing may mark it again.
    peer.shared.state().clear(7, "prefill:80");
    drop(revocation);
    assert!(peer.shared.state().revoked.is_empty());
}

#[test]
fn a_registration_interrupted_by_a_revocation_connects_under_the_fresh_cache() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    // Prefill acknowledges only a cache other than the one registering now,
    // so the room's first registration waits.
    let replaced = peer.cache_id();
    let pending = replaced.clone();
    let (prefill, _received) = answering_prefill(move |id, cache_id| {
        if cache_id == pending {
            Vec::new()
        } else {
            acknowledge(id, cache_id)
        }
    });
    let server = bootstrap_to(prefill.port(), None);
    peer.register("r", &bootstrap(server.port(), 1)).unwrap();
    until(|| !peer.shared.state().registering.is_empty());
    // A revocation replaces the transfer engine and cache identity meanwhile.
    peer.shared.state().revoking = true;
    let mut revocation = Revocation {
        shared: peer.shared.clone(),
        retry_at: Instant::now(),
        ended: false,
        replaced_cache_id: None,
    };
    peer.shared.revoke(&mut revocation);
    drop(revocation);
    assert_ne!(peer.cache_id(), replaced);
    // The room gives up the replaced cache's registration and connects again
    // under the fresh one, instead of waiting until its budget runs out.
    let deadline = Instant::now() + REGISTRATION_TIMEOUT / 2;
    let mut events = Vec::new();
    while !events.contains(&PdEvent::Bootstrapped("r".to_owned())) {
        assert!(Instant::now() < deadline, "not connected: {events:?}");
        events.extend(peer.poll(&mut mesh, &group).unwrap());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(events, [PdEvent::Bootstrapped("r".to_owned())]);
}

/// A real control peer that registers a room and receives its manifest but
/// deliberately withholds cancellation acknowledgements (a lost writer).
fn admit_for_retirement(
    peer: &mut DecodePeer,
    outbox: &DecodeOutbox,
    mesh: &mut Mesh,
    group: &Group,
    server: &BootstrapServer,
) {
    peer.register("retiring", &bootstrap(server.port(), 42))
        .unwrap();
    event(peer, mesh, group, PdEvent::Bootstrapped("retiring".into()));
    outbox.receive(
        "retiring",
        42,
        0,
        br#"{"groups":[],"prefix_len":0,"prompt_len":16,"state_prefix_cached":false}"#,
    );
}

#[test]
fn retirement_timeout_fails_without_releasing_unfenced_pages() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(Duration::from_millis(100)),
        "tcp",
    );
    let (_writer, _received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    // A slow, still-live receive is not a reason to restart the engine.
    thread::sleep(Duration::from_millis(150));
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    peer.cancel("retiring");
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("retiring".into()),
    );
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match peer.poll(&mut mesh, &group) {
            Err(error) => {
                assert!(
                    error.to_string().contains("retirement timed out"),
                    "{error}"
                );
                break;
            }
            Ok(events) => assert!(
                events.is_empty(),
                "pages retired without a fence: {events:?}"
            ),
        }
        assert!(Instant::now() < deadline, "missing retirement timeout");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(peer.has_in_flight());
    assert!(outbox.release_registration().is_err());
}

#[test]
fn omitted_retirement_timeout_keeps_pages_pinned_until_a_late_ack() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(1),
        None,
        "tcp",
    );
    let (writer, _received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    peer.cancel("retiring");
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("retiring".into()),
    );
    let deadline = Instant::now() + Duration::from_millis(1250);
    while Instant::now() < deadline {
        assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
        thread::sleep(Duration::from_millis(5));
    }
    assert!(outbox.release_registration().is_err());
    writer
        .send(
            "127.0.0.1",
            peer.port(),
            wire::cancellation_ack_frames(42, &peer.cache_id(), 0),
        )
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Stopped("retiring".into()),
    );
    assert!(!peer.has_in_flight());
    outbox.release_registration().unwrap();
}

#[test]
fn cancellation_ack_prevents_retirement_timeout_and_next_request_can_start() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(Duration::from_secs(1)),
        "tcp",
    );
    let (writer, _received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    peer.cancel("retiring");
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("retiring".into()),
    );
    writer
        .send(
            "127.0.0.1",
            peer.port(),
            wire::cancellation_ack_frames(42, &peer.cache_id(), 0),
        )
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Stopped("retiring".into()),
    );
    thread::sleep(Duration::from_millis(1100));
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    peer.register("next", &bootstrap(server.port(), 43))
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("next".into()),
    );
    // Cancellation before a manifest never needs a writer acknowledgement.
    peer.cancel("next");
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Stopped("next".into()),
    );
}

#[test]
fn one_rank_retirement_timeout_stops_the_whole_replica_without_a_false_stopped_event() {
    let listeners: Vec<_> = (0..2)
        .map(|_| Listener::bind("127.0.0.1").unwrap())
        .collect();
    let addresses: Vec<_> = listeners
        .iter()
        .map(|l| format!("127.0.0.1:{}", l.port().unwrap()))
        .collect();
    thread::scope(|scope| {
        let workers: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let addresses = &addresses;
                scope.spawn(move || {
                    let native = NativeLibrary::new();
                    let (mut peer, outbox, mut setup_mesh, setup_group) =
                        setup_with_retirement_timeout(
                            &native,
                            Duration::from_secs(60),
                            Duration::from_secs(60),
                            Some(Duration::from_millis(100)),
                            "tcp",
                        );
                    let (writer, _received, server) = prefill_node(None);
                    admit_for_retirement(
                        &mut peer,
                        &outbox,
                        &mut setup_mesh,
                        &setup_group,
                        &server,
                    );
                    let mut mesh =
                        Mesh::connect(rank, listener, addresses, Duration::from_secs(3)).unwrap();
                    let group = Group::new(0, vec![0, 1], rank).unwrap();
                    peer.cancel("retiring");
                    event(
                        &mut peer,
                        &mut mesh,
                        &group,
                        PdEvent::Failed("retiring".into()),
                    );
                    // Rank 0 has a fence, rank 1 does not. All ranks must fail.
                    if rank == 0 {
                        writer
                            .send(
                                "127.0.0.1",
                                peer.port(),
                                wire::cancellation_ack_frames(42, &peer.cache_id(), 0),
                            )
                            .unwrap();
                    }
                    let deadline = Instant::now() + Duration::from_secs(3);
                    loop {
                        match peer.poll(&mut mesh, &group) {
                            Err(error) => {
                                assert!(error.to_string().contains("retirement timed out"));
                                break;
                            }
                            Ok(events) => assert!(events.is_empty(), "{events:?}"),
                        }
                        assert!(Instant::now() < deadline);
                        thread::sleep(Duration::from_millis(5));
                    }
                    assert!(peer.has_in_flight());
                    assert!(outbox.release_registration().is_err());
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    });
}

/// The pinned bound belongs to the room: the first acknowledgment from each
/// target restarts it while it still waits for another target's.
#[test]
fn a_room_restarts_its_pinned_bound_for_a_targets_first_acknowledgment() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    peer.pinned_timeout = Duration::from_secs(60);
    let room = 11;
    let failed_at = Instant::now() - Duration::from_secs(600);
    {
        let mut state = peer.shared.state();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Failed);
        // An admitted room whose manifest named this cache: its cancellation
        // is only retired once every target acknowledges.
        state.admissions.insert(room, 1);
        state.targets.insert(
            room,
            Arc::new(vec![
                Target {
                    rank: 0,
                    host: "127.0.0.1".to_owned(),
                    port: 41000,
                    is_dummy: false,
                },
                Target {
                    rank: 1,
                    host: "127.0.0.1".to_owned(),
                    port: 41001,
                    is_dummy: false,
                },
                Target {
                    rank: 2,
                    host: "127.0.0.1".to_owned(),
                    port: 41002,
                    is_dummy: false,
                },
            ]),
        );
        state.cancellations.insert(
            room,
            Cancellation {
                cache_id: "cache".to_owned(),
                ..Cancellation::default()
            },
        );
        // This rank has no fence to offer, so a room that waits out its
        // bound is reported.
        state.revocation_start_failed = true;
    }
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: failed_at,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since: failed_at,
            }),
        },
    );
    // One target acknowledges now; the other never does.
    peer.shared
        .state()
        .acknowledge_cancellation(room, "cache", 0);
    // A retransmission from the same target adds nothing: the clock moves
    // only on a target's first acknowledgment.
    let acked = *peer
        .shared
        .state()
        .last_cancellation_ack
        .get(&room)
        .unwrap();
    peer.shared
        .state()
        .acknowledge_cancellation(room, "cache", 0);
    assert_eq!(
        *peer
            .shared
            .state()
            .last_cancellation_ack
            .get(&room)
            .unwrap(),
        acked
    );
    let acked_at = Instant::now();
    // The failure is ten minutes old, but the room's own acknowledgment
    // restarted its clock: it is not idle for `pinned_timeout` yet.
    assert_eq!(
        peer.check_pinned(acked_at + peer.pinned_timeout - Duration::from_secs(1)),
        0,
        "its own acknowledgment restarts the bound"
    );
    // Once its own clock runs out, the room is counted.
    assert_eq!(
        peer.check_pinned(acked_at + peer.pinned_timeout + Duration::from_secs(1)),
        1,
        "the bound elapses from the room's own last acknowledgment"
    );
    // Another target's first acknowledgment restarts the clock too: backdate
    // the room's clock, let the second target answer, and the bound runs from
    // there while the third target still has not.
    peer.shared
        .state()
        .last_cancellation_ack
        .insert(room, failed_at);
    peer.shared
        .state()
        .acknowledge_cancellation(room, "cache", 1);
    let again_at = Instant::now();
    assert_eq!(
        peer.check_pinned(again_at + peer.pinned_timeout - Duration::from_secs(1)),
        0,
        "another target's first acknowledgment restarts the bound"
    );
    assert_eq!(
        peer.check_pinned(again_at + peer.pinned_timeout + Duration::from_secs(1)),
        1,
        "the bound elapses from that acknowledgment"
    );
    // A retired room leaves no progress behind for a reused room id.
    peer.shared.state().clear(room, "127.0.0.1:41000");
    assert!(peer.shared.state().last_cancellation_ack.is_empty());
}

/// A failed deregistration only unfences the rooms whose manifests named the
/// engine it left registered: a later engine's rooms can still be retired.
#[test]
fn a_failed_deregistration_unfences_only_its_own_engine_rooms() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    peer.pinned_timeout = Duration::from_secs(60);
    let room = 11;
    let failed_at = Instant::now() - Duration::from_secs(600);
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: failed_at,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since: failed_at,
            }),
        },
    );
    {
        let mut state = peer.shared.state();
        state.unfenced_caches.insert("old".to_owned());
        // The room's manifest named a later engine than the unfenced one.
        state.attached_caches.insert(room, "new".to_owned());
    }
    // It counts in the gauge, but its own engine can still be fenced, so no
    // pinned log.
    assert_eq!(peer.check_pinned(Instant::now()), 1);
    assert!(peer.pinned_logged_at.is_none());
    // A room whose manifest named the unfenceable engine is logged.
    peer.shared
        .state()
        .attached_caches
        .insert(room, "old".to_owned());
    assert_eq!(peer.check_pinned(Instant::now()), 1);
    assert!(peer.pinned_logged_at.is_some());
}

/// A running revocation is bounded by the pinned budget in both diagnostics:
/// while its own native calls may still return it may still fence, so the
/// pinned report waits even though the room has been idle past its bound.
#[test]
fn a_running_revocation_holds_the_pinned_report_to_the_same_bound() {
    let native = NativeLibrary::new();
    let directory = std::env::temp_dir().join(format!("ts-pd-pinned-bound-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let (mut peer, _outbox, _mesh, _group) = setup_with_metrics(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(metrics),
    );
    peer.pinned_timeout = Duration::from_secs(600);
    let room = 11;
    let failed_at = Instant::now() - Duration::from_secs(3600);
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: failed_at,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since: failed_at,
            }),
        },
    );
    // Past the receive budget but inside the pinned budget: the revocation
    // may still return and fence, so the pinned log waits.
    {
        let mut state = peer.shared.state();
        // The room attached under the current engine; only its cancellation
        // acknowledgment is outstanding.
        let cache = state.cache_id.clone();
        state.attached_caches.insert(room, cache);
        state.revoking = true;
        state.revocation_started = Some(Instant::now() - Duration::from_secs(120));
    }
    assert_eq!(peer.check_pinned(Instant::now()), 1);
    peer.check_revocation_hang(Instant::now());
    assert!(
        peer.pinned_logged_at.is_none(),
        "a revocation that may still fence suppresses the pinned log"
    );
    // Both diagnostics agree: the hung gauge stays 0 inside the budget.
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        0.0
    );
    // The pinned gauge counts the room on every transport, even while the
    // revocation could still fence; only the log waits.
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        1.0
    );
    let samples = transfer_labeled_samples(&directory, "tokenspeed:kv_transfer_pinned_rooms");
    assert_eq!(samples.len(), 1, "{samples:?}");
    let labels = samples[0]["labels"].as_object().unwrap();
    assert_eq!(
        labels.get("rank").and_then(|value| value.as_str()),
        Some("0")
    );
    assert_eq!(labels.len(), 3, "{labels:?}");
    // Past the pinned budget the revocation fences nothing, so the room is
    // logged and the hung gauge flips with it.
    peer.shared.state().revocation_started = Some(Instant::now() - Duration::from_secs(601));
    assert_eq!(peer.check_pinned(Instant::now()), 1);
    peer.check_revocation_hang(Instant::now());
    assert!(
        peer.pinned_logged_at.is_some(),
        "a revocation past its budget reports the room"
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        1.0
    );
}

/// An empty round clears a stale pinned gauge even with no rooms left, so a
/// rank that retired its last room in an earlier round never keeps reporting
/// it (and a future decoupling of `order` and `receivers` cannot leak it).
#[test]
fn an_empty_round_clears_a_stale_pinned_gauge() {
    let native = NativeLibrary::new();
    let directory = std::env::temp_dir().join(format!("ts-pd-pinned-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let (mut peer, _outbox, mut mesh, group) = setup_with_metrics(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(metrics),
    );
    // A gauge left behind with no room to recount it.
    peer.shared
        .metrics
        .as_ref()
        .unwrap()
        .record_pinned_rooms(1, &peer.shared.engine_rank_label);
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        1.0
    );
    // No room is tracked: the round runs the diagnostics only.
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        0.0
    );
}

/// A pinned room that still awaits a revocation no round has started has no
/// fence yet: on rdma the pinned log must not be suppressed.
#[test]
fn a_pinned_room_awaiting_a_revocation_is_reported() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    peer.pinned_timeout = Duration::from_secs(60);
    let room = 11;
    let failed_at = Instant::now() - Duration::from_secs(600);
    peer.receivers.insert(
        "r".to_owned(),
        Receiver {
            room,
            addr: "127.0.0.1:41000".to_owned(),
            started: failed_at,
            noticed: None,
            local: TransferPoll::Failed,
            concluded: Some(TransferPoll::Failed),
            draining: Some(Draining {
                rid: "r".to_owned(),
                room,
                since: failed_at,
            }),
        },
    );
    {
        let mut state = peer.shared.state();
        let cache = state.cache_id.clone();
        state.tracked.insert(room);
        state.rooms.update(room, TransferPoll::Failed);
        state.admissions.insert(room, 0);
        state.attached_caches.insert(room, cache);
        state.targets.insert(
            room,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: false,
            }]),
        );
        state.cancellations.insert(
            room,
            Cancellation {
                cache_id: "cache".to_owned(),
                ..Cancellation::default()
            },
        );
    }
    assert_eq!(peer.check_pinned(Instant::now()), 1);
    assert!(
        peer.pinned_logged_at.is_some(),
        "a revocation that has not started is no fence"
    );
}

/// A new revocation attempt keeps the failures of earlier attempts until it
/// replaces the transport: until then the rank still has no fence to offer.
#[test]
fn a_new_revocation_attempt_keeps_the_failures_it_has_not_undone() {
    let native = NativeLibrary::new();
    // A region, so the fresh engine has to register before it can fence.
    let region = Arc::new(vec![0u8; 32]);
    let (peer, _outbox, _mesh, _group) = setup_with_regions(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        None,
        vec![(region.as_ptr() as usize, region.len())],
    );
    peer.shared.state().revocation_start_failed = true;
    native.block_creates();
    native.block_register_at(1);
    peer.shared.start_revocation(Instant::now(), Duration::ZERO);
    assert!(native.wait_create_entered(Duration::from_secs(5)));
    assert!(
        peer.shared.state().revocation_start_failed,
        "an attempt that has not replaced the transport undoes nothing"
    );
    // Creation succeeded; the registration still has to return before the
    // fence is installed, so the count must survive that window too.
    native.release_creates();
    assert!(native.wait_register_entered(Duration::from_secs(5)));
    assert!(
        peer.shared.state().revocation_start_failed,
        "a created engine has not replaced the transport yet"
    );
    native.release_registers();
    until(|| !peer.shared.state().revoking);
    // The fresh engine is in: the count starts over.
    assert!(!peer.shared.state().revocation_start_failed);
}

/// A wake replaces the engine with one that can fence again, so the start
/// failures of the engine it released no longer describe the rank.
#[test]
fn a_wake_restarts_the_revocation_failures() {
    let native = NativeLibrary::new();
    let (peer, outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    peer.shared.state().revocation_start_failed = true;
    outbox.restore_registration().unwrap();
    assert!(!peer.shared.state().revocation_start_failed);
}

/// A revocation is stamped with the instant it starts, not the round's
/// captured entry time: a long round must not age it.
#[test]
fn a_revocation_is_stamped_when_it_starts() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    native.block_creates();
    peer.shared
        .start_revocation(Instant::now() - Duration::from_secs(3600), Duration::ZERO);
    assert!(native.wait_create_entered(Duration::from_secs(5)));
    let started = peer
        .shared
        .state()
        .revocation_started
        .expect("the revocation is running");
    assert!(started.elapsed() < Duration::from_secs(5), "{started:?}");
    native.release_creates();
    until(|| !peer.shared.state().revoking);
}

/// A revocation that unwinds after installing its fresh engine never
/// deregistered the engine it replaced: the cache must stay unfenced.
#[test]
fn a_revocation_that_unwinds_after_installing_unfences_the_cache() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    drop(Revocation {
        shared: peer.shared.clone(),
        retry_at: Instant::now(),
        ended: false,
        replaced_cache_id: Some("replaced".to_owned()),
    });
    let state = peer.shared.state();
    assert!(state.unfenced_caches.contains("replaced"));
    // The fresh engine was installed, so rooms under it still have a fence:
    // only the replaced cache identity is unfenced, not a start failure.
    assert!(!state.revocation_start_failed);
}

/// A revocation attempt that never reaches a conclusion installed no fence:
/// it counts like one that could not create a fresh engine, so the rooms it
/// cannot retire are still reported.
#[test]
fn a_revocation_that_never_concludes_counts_as_a_start_failure() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    {
        let mut state = peer.shared.state();
        state.revoking = true;
        state.revocation_started = Some(Instant::now());
        state.revocation_start_failed = false;
    }
    // Dropping an attempt that never called `end` (a failed spawn, an unwind)
    // is exactly the case the count exists for.
    drop(Revocation {
        shared: peer.shared.clone(),
        retry_at: Instant::now(),
        ended: false,
        replaced_cache_id: None,
    });
    let state = peer.shared.state();
    assert!(state.revocation_start_failed);
    assert!(!state.revoking);
    assert!(state.revocation_not_before.is_some());
}

/// A revocation that never returns holds the rank out of service — no room
/// connects and the cache is not released — so it is reported on its own, not
/// by the rooms still draining, even in a round with none left.
#[test]
fn a_hung_revocation_is_reported_with_no_room_left() {
    let native = NativeLibrary::new();
    let directory =
        std::env::temp_dir().join(format!("ts-pd-hung-revocation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let (mut peer, _outbox, mut mesh, group) = setup_with_metrics(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(metrics),
    );
    peer.pinned_timeout = Duration::from_secs(1);
    {
        let mut state = peer.shared.state();
        state.revoking = true;
        state.revocation_started = Some(Instant::now() - Duration::from_secs(2));
    }
    // No room drains, and the empty round reports it anyway.
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        1.0
    );
    // Under the bound, the same state reports nothing.
    peer.shared.state().revocation_started = Some(Instant::now());
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        0.0
    );
    // Zero disables the bound: a revocation older than any positive bound is
    // neither reported nor counted.
    peer.pinned_timeout = Duration::ZERO;
    peer.shared.state().revocation_started = Some(Instant::now() - Duration::from_secs(3600));
    assert!(!peer.check_revocation_hang(Instant::now()));
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        0.0
    );
}

/// An admission that reaches the remote prefill before its route attached has
/// nowhere to send its manifest, so it fails its room instead of recording an
/// admission no writer will ever serve.
#[test]
fn an_admission_without_a_route_fails_its_room() {
    let native = NativeLibrary::new();
    let (peer, outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    {
        let mut state = peer.shared.state();
        state.tracked.insert(7);
        state.rooms_by_rid.insert("r".to_owned(), 7);
        state.rooms.update(7, TransferPoll::Bootstrapping);
    }
    let logs = captured(|| outbox.receive("r", 7, 3, b"manifest"));
    let state = peer.shared.state();
    assert_eq!(state.rooms.get(7), Some(TransferPoll::Failed));
    assert!(!state.admissions.contains_key(&7));
    assert_eq!(
        state.rooms.failure(7),
        Some("the request reached its remote prefill before its route attached")
    );
    assert!(
        logs.contains("event=ts_decode_admission_without_route"),
        "{logs}"
    );
    assert!(logs.contains("room=7"), "{logs}");
}

/// An admission whose route attached under a transfer engine a revocation has
/// since replaced fails its room: its manifest would name an engine its writes
/// never registered with, so no revocation could retire it later.
#[test]
fn an_admission_after_its_cache_was_replaced_fails_its_room() {
    let native = NativeLibrary::new();
    let (peer, outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    {
        let mut state = peer.shared.state();
        state.cache_id = "current".to_owned();
        state.tracked.insert(7);
        state.rooms_by_rid.insert("r".to_owned(), 7);
        state.rooms.update(7, TransferPoll::Bootstrapping);
        state.attached_caches.insert(7, "replaced".to_owned());
        state.targets.insert(
            7,
            Arc::new(vec![Target {
                rank: 0,
                host: "127.0.0.1".to_owned(),
                port: 41000,
                is_dummy: true,
            }]),
        );
    }
    outbox.receive("r", 7, 3, b"manifest");
    let state = peer.shared.state();
    assert_eq!(state.rooms.get(7), Some(TransferPoll::Failed));
    assert!(!state.admissions.contains_key(&7));
    assert_eq!(
        state.rooms.failure(7),
        Some("the request's route attached under a replaced transfer engine")
    );
}

/// A cancellation acknowledgment is logged with the Prefill rank and how many
/// of the room's targets have answered; a retransmission adds no event.
#[test]
fn a_cancellation_ack_is_logged_with_its_rank_and_counts() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let room = 7;
    {
        let mut state = peer.shared.state();
        state.targets.insert(
            room,
            Arc::new(vec![
                Target {
                    rank: 0,
                    host: "127.0.0.1".to_owned(),
                    port: 41000,
                    is_dummy: false,
                },
                Target {
                    rank: 1,
                    host: "127.0.0.1".to_owned(),
                    port: 41001,
                    is_dummy: false,
                },
            ]),
        );
        state.cancellations.insert(
            room,
            Cancellation {
                cache_id: "cache".to_owned(),
                ..Cancellation::default()
            },
        );
    }
    let first = peer
        .shared
        .state()
        .acknowledge_cancellation(room, "cache", 0);
    let retransmission = peer
        .shared
        .state()
        .acknowledge_cancellation(room, "cache", 0);
    // Only a target's first acknowledgment is reported.
    assert_eq!(first.as_ref().map(|ack| ack.acknowledged), Some(1));
    assert!(retransmission.is_none());
    let logs = captured(|| {
        if let Some(ack) = &first {
            super::log_cancellation_ack(ack);
        }
    });
    assert_eq!(
        logs.matches("event=ts_decode_cancellation_ack").count(),
        1,
        "{logs}"
    );
    assert!(logs.contains("room=7"), "{logs}");
    assert!(logs.contains("prefill_rank=0"), "{logs}");
    assert!(logs.contains("acknowledged=1"), "{logs}");
    assert!(logs.contains("targets=2"), "{logs}");
}

/// A failed deregistration keeps the cache registered for the rest of the
/// process's life: the rank must stay reported after every room retires,
/// which the room-scoped gauges cannot show.
#[test]
fn a_failed_deregistration_keeps_the_rank_reported_after_its_rooms_retire() {
    let native = NativeLibrary::new();
    let directory = std::env::temp_dir().join(format!("ts-pd-unreleasable-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let (mut peer, outbox, mut mesh, group) = setup_with_metrics(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(metrics),
    );
    peer.shared
        .state()
        .unfenced_caches
        .insert("replaced".to_owned());
    // No room is draining: exactly the state in which the room-scoped gauges
    // read zero while the cache can never be released. It is reported from
    // the diagnostics entry and from an empty poll, and with the pinned bound
    // disabled, because it does not depend on either.
    peer.pinned_timeout = Duration::ZERO;
    peer.observe();
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_unreleasable"),
        1.0
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        0.0
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_hung_revocations"),
        0.0
    );
    // An empty round reports it too.
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_unreleasable"),
        1.0
    );
    // The same rank refuses every cache release for the rest of its life.
    assert!(outbox
        .release_registration()
        .unwrap_err()
        .contains("kept it registered"));
}
