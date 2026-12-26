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
use crate::{net::Sockets, tests_support::NativeLibrary, BootstrapServer, PeerConfig, Registry};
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
    start_decode(DecodeConfig {
        peer: PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: protocol.to_owned(),
            ib_device: String::new(),
            regions: Vec::new(),
            engine_rank: 0,
            metrics: None,
        },
        arena_base: 0x1000,
        layout: crate::layout::contract::tests::wire().into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout,
        retirement_timeout,
        heartbeat_interval,
        heartbeat_max_failures: 2,
    })
}

fn start_decode(config: DecodeConfig) -> (DecodePeer, DecodeOutbox, Mesh, Group) {
    let (peer, outbox) = DecodePeer::start(config).unwrap();
    let listener = Listener::bind("127.0.0.1").unwrap();
    let address = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[address], Duration::from_secs(2)).unwrap();
    (peer, outbox, mesh, Group::new(0, vec![0], 0).unwrap())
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
                .lose_node(&join_host_port(&info.host, info.port));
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
    assert!(peer.connect.is_empty());
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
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
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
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
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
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
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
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
fn a_timeout_release_allows_the_drained_cache_to_sleep_and_wake() {
    let native = NativeLibrary::new();
    let cache = [0u8; 64];
    let budget = Duration::from_secs(2);
    let (mut peer, outbox, mut mesh, group) = start_decode(DecodeConfig {
        peer: PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "ascend_direct".to_owned(),
            ib_device: String::new(),
            regions: vec![(cache.as_ptr() as usize, cache.len())],
            engine_rank: 0,
            metrics: None,
        },
        arena_base: cache.as_ptr() as u64,
        layout: crate::layout::contract::tests::wire().into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout: budget,
        retirement_timeout: Some(Duration::from_millis(50)),
        heartbeat_interval: Duration::from_secs(60),
        heartbeat_max_failures: 2,
    });
    let (_writer, _received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    assert!(outbox.release_registration().is_err());
    let cache_id = peer.cache_id();
    peer.cancel("retiring");
    let mut events = Vec::new();
    until(|| {
        events.extend(peer.poll(&mut mesh, &group).unwrap());
        !peer.has_in_flight()
    });
    assert_eq!(
        events,
        [
            PdEvent::Failed("retiring".into()),
            PdEvent::Stopped("retiring".into())
        ],
    );
    assert_eq!(peer.cache_id(), cache_id);
    assert!(peer.shared.state().retiring.contains_key(&42));
    outbox.release_registration().unwrap();
    outbox.restore_registration().unwrap();
    assert_ne!(peer.cache_id(), cache_id);
    assert!(peer.shared.state().retiring.is_empty());
    peer.register("next", &bootstrap(server.port(), 43))
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("next".into()),
    );
}

#[test]
fn one_ranks_cancel_deadline_leaves_healthy_receives_running() {
    let budget = Duration::from_secs(60);
    let listeners = [
        Listener::bind("127.0.0.1").unwrap(),
        Listener::bind("127.0.0.1").unwrap(),
    ];
    let addresses = listeners
        .each_ref()
        .map(|l| format!("127.0.0.1:{}", l.port().unwrap()));
    thread::scope(|scope| {
        for (rank, listener) in listeners.into_iter().enumerate() {
            let addresses = &addresses;
            scope.spawn(move || {
                let native = NativeLibrary::new();
                let (mut peer, outbox, mut local, single) = setup(&native, budget, budget);
                let (_missing, _messages, stalled) = prefill_node(None);
                let (healthy, _messages2, live) = prefill_node(None);
                admit_for_retirement(&mut peer, &outbox, &mut local, &single, &stalled);
                peer.register("healthy", &bootstrap(live.port(), 43))
                    .unwrap();
                event(
                    &mut peer,
                    &mut local,
                    &single,
                    PdEvent::Bootstrapped("healthy".into()),
                );
                outbox.receive(
                    "healthy",
                    43,
                    1,
                    br#"{"groups":[],"prefix_len":0,"prompt_len":16,"state_prefix_cached":false}"#,
                );
                let cache_id = peer.cache_id();
                let mut mesh =
                    Mesh::connect(rank, listener, addresses, Duration::from_secs(3)).unwrap();
                let group = Group::new(0, vec![0, 1], rank).unwrap();
                peer.cancel("retiring");
                assert_eq!(
                    peer.poll(&mut mesh, &group).unwrap(),
                    [PdEvent::Failed("retiring".into())]
                );

                // One rank's CancelAck grace expires while its peer is still waiting.
                let expired = Instant::now() - budget;
                if rank == 0 {
                    peer.shared
                        .state()
                        .cancellations
                        .get_mut(&42)
                        .unwrap()
                        .first_send_at = Some(expired);
                }
                assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
                let mut status = StatusMessage::bare(43, TransferPoll::Success, 0);
                status.bootstrap_token = 17 + rank as i64;
                healthy
                    .send("127.0.0.1", peer.port(), status.to_frames())
                    .unwrap();
                until(|| peer.shared.state().rooms.get(43) == Some(TransferPoll::Success));
                let events = peer.poll(&mut mesh, &group).unwrap();
                assert!(matches!(&events[..], [PdEvent::RemotePrefillDone(done)]
                    if done.rid == "healthy" && done.bootstrap_token == 17 + rank as i32));
                assert_eq!(peer.cache_id(), cache_id);
                peer.shared
                    .state()
                    .cancellations
                    .get_mut(&42)
                    .unwrap()
                    .first_send_at = Some(expired);
                assert_eq!(
                    peer.poll(&mut mesh, &group).unwrap(),
                    [PdEvent::Stopped("retiring".into())]
                );
                assert!(!peer.has_in_flight());

                // Only one rank has received the late ACK. Both must reject reuse.
                if rank == 0 {
                    peer.shared
                        .state()
                        .acknowledge_cancellation(42, &cache_id, 0);
                }
                assert_eq!(peer.shared.state().retiring.contains_key(&42), rank == 1);
                let (_other, messages, deferred) = prefill_node(Some("deferred"));
                let endpoint = format!("127.0.0.1:{}", deferred.port());
                peer.register("reuse", &bootstrap(deferred.port(), 42))
                    .unwrap();
                assert!(!peer.shared.state().tracked.contains(&42));
                assert!(!peer.connect.contains_key(&endpoint));
                if rank == 0 {
                    peer.cancel("reuse");
                }
                assert_eq!(
                    peer.poll(&mut mesh, &group).unwrap(),
                    [
                        PdEvent::BootstrapFailed {
                            rid: "reuse".into(),
                            room: 42
                        },
                        PdEvent::Stopped("reuse".into()),
                    ]
                );
                assert!(!peer.has_in_flight());
                assert!(!peer.has_room(42));
                assert!(!peer.connect.contains_key(&endpoint));
                assert!(messages.try_recv().is_err());
                {
                    let state = peer.shared.state();
                    assert_eq!(state.retiring.contains_key(&42), rank == 1);
                    assert!(!state.cancellations.contains_key(&42));
                    assert!(!state.admissions.contains_key(&42));
                    assert!(state.rooms_by_rid.is_empty());
                }

                // A unilateral abort before connection must not affect another
                // room's bootstrap in the same collective.
                peer.register("abort", &bootstrap(deferred.port(), 44))
                    .unwrap();
                peer.register("next", &bootstrap(live.port(), 45)).unwrap();
                if rank == 1 {
                    peer.cancel("abort");
                }
                assert_eq!(
                    peer.poll(&mut mesh, &group).unwrap(),
                    [
                        PdEvent::Failed("abort".into()),
                        PdEvent::Stopped("abort".into())
                    ]
                );
                assert!(!peer.connect.contains_key(&endpoint));
                assert!(messages.try_recv().is_err());
                assert!(!peer.shared.state().tracked.contains(&44));
                assert!(peer.shared.state().tracked.contains(&45));
                event(
                    &mut peer,
                    &mut mesh,
                    &group,
                    PdEvent::Bootstrapped("next".into()),
                );
            });
        }
    });
}

#[test]
fn receive_timeout_starts_a_fresh_ack_grace_and_retries_keep_the_first_send_time() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(1),
        None,
        "tcp",
    );
    let (_writer, received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    peer.shared
        .state()
        .waiting_since
        .insert(42, Instant::now() - Duration::from_secs(300));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [PdEvent::Failed("retiring".into())]
    );
    let first = peer.shared.state().cancellations[&42]
        .first_send_at
        .unwrap();
    assert!(outbox.release_registration().is_err());
    until(|| received.try_iter().any(|msg| wire::is_cancellation(&msg)));
    // Exercise the real send retry without sleeping for 60 seconds.
    peer.shared
        .state()
        .cancellations
        .get_mut(&42)
        .unwrap()
        .last_send_at = Some(first - Duration::from_secs(2));
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        peer.shared.state().cancellations[&42].first_send_at,
        Some(first)
    );
    let mut cancel_count = 0;
    until(|| {
        cancel_count += received
            .try_iter()
            .filter(|msg| wire::is_cancellation(msg))
            .count();
        cancel_count >= 1
    });
    peer.shared
        .state()
        .cancellations
        .get_mut(&42)
        .unwrap()
        .first_send_at = Some(Instant::now() - Duration::from_secs(60));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [PdEvent::Stopped("retiring".into())]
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

/// Poll `peer` for `span`, every few milliseconds, running `beat` before
/// each poll; returns every event seen.
fn poll_for(
    peer: &mut DecodePeer,
    mesh: &mut Mesh,
    group: &Group,
    span: Duration,
    mut beat: impl FnMut(),
) -> Vec<PdEvent> {
    let deadline = Instant::now() + span;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        beat();
        events.extend(peer.poll(mesh, group).unwrap());
        thread::sleep(Duration::from_millis(5));
    }
    events
}

/// A Prefill rank's progress reports on `room`, at most every 100 ms.
fn progress_beat(prefill: &Sockets, decode_port: u16, room: u64) -> impl FnMut() + '_ {
    let mut sent: Option<Instant> = None;
    move || {
        if sent.is_none_or(|at| at.elapsed() >= Duration::from_millis(100)) {
            sent = Some(Instant::now());
            prefill
                .send(
                    "127.0.0.1",
                    decode_port,
                    wire::prefill_progress_frames(0, &[room]),
                )
                .unwrap();
        }
    }
}

#[test]
fn a_prefill_that_reports_progress_keeps_an_announced_room_waiting_past_the_timeout() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_millis(600));
    let (prefill, _received, server) = prefill_node(Some("deferred"));
    peer.register("long", &bootstrap(server.port(), 5)).unwrap();
    // A long queue or prompt on the Prefill node: no notice for three
    // timeouts, but a progress report every 100 ms.
    let port = peer.port();
    let events = poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1800),
        progress_beat(&prefill, port, 5),
    );
    assert_eq!(events, []);
    // The reports stop (the Prefill node stopped or forgot the request):
    // the room fails one timeout after the last.
    let silent = Instant::now();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("long".to_owned()),
    );
    assert!(silent.elapsed() >= Duration::from_millis(400));
}

#[test]
fn progress_reports_keep_a_published_room_waiting_for_its_kv_only_from_its_own_prefill_ranks() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_millis(600));
    let (prefill, _received, server) = prefill_node(None);
    for (rid, room) in [("reported", 6), ("stranger", 7)] {
        peer.register(rid, &bootstrap(server.port(), room)).unwrap();
        event(
            &mut peer,
            &mut mesh,
            &group,
            PdEvent::Bootstrapped(rid.to_owned()),
        );
        receive_manifest(&peer.shared, rid, room, 1, b"{}");
        assert_eq!(
            peer.shared.state().rooms.get(room),
            Some(TransferPoll::WaitingForInput)
        );
    }
    // Room 6 hears from its Prefill rank (0); room 7 only from a rank that
    // is not one of its own, which does not count.
    let port = peer.port();
    let mut own = progress_beat(&prefill, port, 6);
    let mut stranger_sent: Option<Instant> = None;
    let events = poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1800),
        || {
            own();
            if stranger_sent.is_none_or(|at| at.elapsed() >= Duration::from_millis(100)) {
                stranger_sent = Some(Instant::now());
                prefill
                    .send("127.0.0.1", port, wire::prefill_progress_frames(9, &[7]))
                    .unwrap();
            }
        },
    );
    assert!(events.contains(&PdEvent::Failed("stranger".to_owned())));
    assert!(!events.contains(&PdEvent::Failed("reported".to_owned())));
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("reported".to_owned()),
    );
}

/// The rooms of the decode waiting reports in `frames`, with the cache they name.
fn waiting_reports(frames: impl IntoIterator<Item = Vec<bytes::Bytes>>) -> Vec<(String, Vec<u64>)> {
    frames
        .into_iter()
        .filter(|frames| wire::is_decode_waiting(frames))
        .map(|frames| wire::decode_waiting(&frames).unwrap())
        .collect()
}

#[test]
fn a_room_waiting_for_admission_is_reported_to_its_prefill_until_its_manifest_goes_out() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_secs(60));
    let (_prefill, received, server) = prefill_node(None);
    peer.register("queued", &bootstrap(server.port(), 8))
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("queued".to_owned()),
    );
    // Connected and not admitted: reported about once a second.
    poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(2300),
        || {},
    );
    let reports = waiting_reports(received.try_iter());
    assert!(reports.len() >= 2, "{reports:?}");
    assert!(reports
        .iter()
        .all(|report| *report == (peer.cache_id(), vec![8])));
    // Its manifest went out: it waits for the Prefill node now, not for this one.
    receive_manifest(&peer.shared, "queued", 8, 1, b"{}");
    thread::sleep(Duration::from_millis(100));
    while received.try_recv().is_ok() {}
    poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1300),
        || {},
    );
    assert_eq!(waiting_reports(received.try_iter()), []);
}

#[test]
fn an_announced_room_is_reported_waiting_only_once_its_prefill_noticed_it() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_millis(100), Duration::from_secs(60));
    let (prefill, received, server) = prefill_node(Some("deferred"));
    peer.register("announced", &bootstrap(server.port(), 9))
        .unwrap();
    // Before its notice the Prefill node waits for nothing from here.
    poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1300),
        || {},
    );
    assert_eq!(waiting_reports(received.try_iter()), []);
    prefill
        .send(
            "127.0.0.1",
            peer.port(),
            StatusMessage::bare(9, TransferPoll::Bootstrapped, 0).to_frames(),
        )
        .unwrap();
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Bootstrapped("announced".to_owned()),
    );
    poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1300),
        || {},
    );
    assert!(waiting_reports(received.try_iter()).contains(&(peer.cache_id(), vec![9])));
}

#[test]
fn timed_out_receive_retries_only_missing_targets_until_their_ack() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(Duration::from_secs(60)),
        "tcp",
    );
    let (writer, received, server) = prefill_node(None);
    let (other, other_received) = answering_prefill(acknowledge);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    {
        let mut state = peer.shared.state();
        let mut targets = state.targets[&42].as_ref().clone();
        targets.push(Target {
            host: "127.0.0.1".into(),
            port: other.port(),
            rank: 1,
            is_dummy: true,
        });
        state.targets.insert(42, Arc::new(targets));
    }
    peer.cancel("retiring");
    until(|| {
        received
            .try_iter()
            .any(|frame| wire::is_cancellation(&frame))
    });
    until(|| {
        other_received
            .try_iter()
            .any(|frame| wire::is_cancellation(&frame))
    });
    let cache = peer.cache_id();
    writer
        .send(
            "127.0.0.1",
            peer.port(),
            wire::cancellation_ack_frames(42, &cache, 0),
        )
        .unwrap();
    until(|| {
        peer.shared.state().cancellations[&42]
            .acknowledged
            .contains(&0)
    });
    peer.shared
        .state()
        .cancellations
        .get_mut(&42)
        .unwrap()
        .last_send_at = None;
    peer.poll(&mut mesh, &group).unwrap();
    until(|| {
        other_received
            .try_iter()
            .any(|frame| wire::is_cancellation(&frame))
    });
    assert!(
        received.recv_timeout(Duration::from_millis(100)).is_err(),
        "already acknowledged rank was retried"
    );

    peer.shared
        .state()
        .cancellations
        .get_mut(&42)
        .unwrap()
        .first_send_at = Some(Instant::now() - Duration::from_secs(61));
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Stopped("retiring".into()),
    );
    assert!(!peer.has_in_flight());
    assert!(peer.shared.state().admissions.is_empty());
    assert!(peer.shared.state().retiring.contains_key(&42));
    peer.register("reuse", &bootstrap(server.port(), 42))
        .unwrap();
    assert!(peer.has_room(42));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [
            PdEvent::BootstrapFailed {
                rid: "reuse".into(),
                room: 42
            },
            PdEvent::Stopped("reuse".into()),
        ]
    );
    assert!(!peer.has_room(42));
    assert!(!peer.has_in_flight());
    assert!(peer.shared.state().cancellations.is_empty());
    outbox.release_registration().unwrap();
    // No scheduler poll: the background control receiver owns further delivery.
    peer.shared
        .state()
        .retiring
        .get_mut(&42)
        .unwrap()
        .cancellation
        .last_send_at = None;
    until(|| {
        other_received
            .try_iter()
            .any(|frame| wire::is_cancellation(&frame))
    });
    assert!(received.recv_timeout(Duration::from_millis(100)).is_err());
    other
        .send(
            "127.0.0.1",
            peer.port(),
            wire::cancellation_ack_frames(42, &cache, 1),
        )
        .unwrap();
    until(|| peer.shared.state().retiring.is_empty());
    writer
        .send(
            "127.0.0.1",
            peer.port(),
            StatusMessage::bare(42, TransferPoll::Success, 0).to_frames(),
        )
        .unwrap();
    assert!(peer.poll(&mut mesh, &group).unwrap().is_empty());
}

#[test]
fn retired_cancellation_counts_only_due_rounds_and_stops_at_the_limit() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(Duration::from_millis(1)),
        "tcp",
    );
    let (_writer, received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    peer.cancel("retiring");
    until_stopped(
        &mut peer,
        &mut mesh,
        &group,
        "retiring",
        Duration::from_secs(3),
    );
    until(|| {
        received
            .try_iter()
            .any(|frame| wire::is_cancellation(&frame))
    });
    {
        let mut state = peer.shared.state();
        let record = state.retiring.get_mut(&42).unwrap();
        assert_eq!(record.retries_left, MAX_RETIREMENT_RETRIES);
        record.retries_left = 2;
        record.cancellation.last_send_at = Some(Instant::now());
    }
    peer.shared.retry_cancellations();
    assert_eq!(peer.shared.state().retiring[&42].retries_left, 2);

    for remaining in [1, 0] {
        peer.shared
            .state()
            .retiring
            .get_mut(&42)
            .unwrap()
            .cancellation
            .last_send_at = None;
        peer.shared.retry_cancellations();
        until(|| {
            received
                .try_iter()
                .any(|frame| wire::is_cancellation(&frame))
        });
        let state = peer.shared.state();
        assert_eq!(
            state.retiring.get(&42).map(|r| r.retries_left),
            (remaining > 0).then_some(remaining)
        );
    }
    peer.shared.retry_cancellations();
    assert!(received.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn losing_a_node_discards_only_its_slotless_cancellations() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) = setup_with_retirement_timeout(
        &native,
        Duration::from_secs(60),
        Duration::from_secs(60),
        Some(Duration::from_millis(1)),
        "tcp",
    );
    let (_writer, _received, server) = prefill_node(None);
    admit_for_retirement(&mut peer, &outbox, &mut mesh, &group, &server);
    peer.cancel("retiring");
    until_stopped(
        &mut peer,
        &mut mesh,
        &group,
        "retiring",
        Duration::from_secs(3),
    );
    assert!(peer.shared.state().retiring.contains_key(&42));
    peer.shared.lose_node("127.0.0.1:1");
    assert!(peer.shared.state().retiring.contains_key(&42));
    peer.shared
        .lose_node(&format!("127.0.0.1:{}", server.port()));
    assert!(peer.shared.state().retiring.is_empty());
}

#[test]
fn a_room_waits_for_admission_while_this_rank_keeps_admitting_others() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_millis(600));
    let (_prefill, _received, server) = prefill_node(None);
    // A full node: room 20 waits for its pages while the queue moves, one
    // other room admitted every 200 ms.
    let rooms: Vec<u64> = (20..28).collect();
    for &room in &rooms {
        let rid = format!("r{room}");
        peer.register(&rid, &bootstrap(server.port(), room))
            .unwrap();
        event(&mut peer, &mut mesh, &group, PdEvent::Bootstrapped(rid));
    }
    let shared = peer.shared.clone();
    let mut admitted = rooms[1..].iter();
    let mut next_at = Instant::now();
    // Taken before each admission, so never after the peer's record of it.
    let mut last_admitted = Instant::now();
    let events = poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1400),
        || {
            if Instant::now() >= next_at {
                next_at += Duration::from_millis(200);
                if let Some(&room) = admitted.next() {
                    last_admitted = Instant::now();
                    receive_manifest(&shared, &format!("r{room}"), room, 1, b"{}");
                }
            }
        },
    );
    assert!(
        !events.contains(&PdEvent::Failed("r20".to_owned())),
        "{events:?}"
    );
    // The queue stops moving: the room fails one timeout after the last
    // admission.
    event(
        &mut peer,
        &mut mesh,
        &group,
        PdEvent::Failed("r20".to_owned()),
    );
    assert!(last_admitted.elapsed() >= Duration::from_millis(600));
}

#[test]
fn a_room_still_connecting_times_out_while_this_rank_admits_others() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        setup(&native, Duration::from_secs(60), Duration::from_millis(600));
    let (_prefill, _received, server) = prefill_node(None);
    let rooms: Vec<u64> = (20..28).collect();
    for &room in &rooms {
        let rid = format!("r{room}");
        peer.register(&rid, &bootstrap(server.port(), room))
            .unwrap();
        event(&mut peer, &mut mesh, &group, PdEvent::Bootstrapped(rid));
    }
    // Its bootstrap server never answers the route lookup: the room stays
    // connecting, outside this rank's admission queue.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = silent.local_addr().unwrap().port();
    peer.register("connecting", &bootstrap(port, 40)).unwrap();
    let shared = peer.shared.clone();
    let mut admitted = rooms.iter();
    let mut next_at = Instant::now();
    let events = poll_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1400),
        || {
            if Instant::now() >= next_at {
                next_at += Duration::from_millis(200);
                if let Some(&room) = admitted.next() {
                    receive_manifest(&shared, &format!("r{room}"), room, 1, b"{}");
                }
            }
        },
    );
    // It fails one timeout after it registered, although this rank kept
    // admitting other rooms meanwhile.
    assert!(
        events.contains(&PdEvent::Failed("connecting".to_owned())),
        "{events:?}"
    );
    drop(silent);
}
