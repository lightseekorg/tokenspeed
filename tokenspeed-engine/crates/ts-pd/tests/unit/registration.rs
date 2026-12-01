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

//! Cache identity retirement through the real registration and request handlers.

use super::*;
use crate::tests_support::NativeLibrary;

fn layout(base: Option<u64>) -> String {
    let mut value: serde_json::Value =
        serde_json::from_str(&crate::layout::contract::tests::wire()).unwrap();
    if let Some(base) = base {
        value["field_addresses"] = serde_json::json!({
            "layer.0.kv": base, "layer.1.state": base + 16,
        });
    }
    value.to_string()
}

fn shared(native: &NativeLibrary) -> Shared {
    let (incoming, _received) = mpsc::channel();
    let transport = Transport::start(
        &PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: vec![],
            engine_rank: 0,
            metrics: None,
        },
        incoming,
    )
    .unwrap();
    Shared {
        transport,
        layout: PrefillLayout {
            local: Contract::from_wire(layout(Some(0x1000)).as_bytes()).unwrap(),
            wire: Contract::from_wire(layout(None).as_bytes()).unwrap(),
            arena_base: 0x1000,
            tp_size: 1,
            tp_rank: 0,
            pp_rank: 0,
            fields_by_stage: vec![vec!["layer.0.kv".to_owned(), "layer.1.state".to_owned()]],
        },
        state: Mutex::new(State::default()),
        status_rank: 0,
        failed_session_ttl: Duration::from_secs(30),
        metrics: None,
        layerwise: None,
        deferred: false,
        interval_fields: vec![],
        metadata_ready: Condvar::new(),
        incast: IncastConfig::default(),
        transfer_queues: Vec::new(),
    }
}

fn registration(cache: &str, session: &str, port: u16) -> Vec<Bytes> {
    wire::registration_frames(
        "127.0.0.1",
        port,
        session,
        cache,
        0x2000,
        layout(Some(0x2000)).as_bytes(),
        1,
        0,
        7,
    )
}

fn register(peer: &Shared, cache: &str, session: &str, port: u16) {
    let frames = registration(cache, session, port);
    peer.plan_registration(&frames)
        .expect("individually valid registration");
    peer.handle_registration(&frames);
}

fn preallocate(peer: &Shared, cache: &str, room: u64) -> Result<(), String> {
    let manifest = serde_json::json!({"groups": [
        {"group_id": "history", "block_ids": [1]},
        {"group_id": "state", "block_ids": [2]}],
        "prefix_len": 0, "prompt_len": 2, "state_prefix_cached": false})
    .to_string();
    peer.accept_preallocation(
        room,
        cache,
        &wire::preallocation_frames(room, cache, Some(manifest.as_bytes())),
    )
}

#[test]
fn identical_registration_remains_idempotent() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
}

#[test]
fn a_rebuilt_decode_can_reuse_an_idle_transport_address() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    // The request ended; its old cache registration remains until replacement.
    peer.state().clear(1);
    register(&peer, "cache-b", "127.0.0.1:41001", 42002);
    assert_eq!(preallocate(&peer, "cache-b", 2), Ok(()));
    assert_eq!(peer.state().registrations.len(), 1);
    assert!(preallocate(&peer, "cache-a", 3)
        .unwrap_err()
        .contains("unregistered"));
    // Neither a delayed old registration nor pre-allocation can evict cache-b.
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-b", 4), Ok(()));
    assert_eq!(peer.state().registrations.len(), 1);
}

#[test]
fn waking_at_a_new_address_retires_the_old_cache_at_the_same_control_socket() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    let planned = peer
        .plan_registration(&registration("cache-a", "127.0.0.1:41001", 42001))
        .unwrap();
    register(&peer, "cache-b", "127.0.0.1:41002", 42001);
    assert_eq!(peer.state().rooms.get(1), Some(TransferPoll::Failed));
    assert_eq!(peer.state().registrations.len(), 1);
    assert_eq!(preallocate(&peer, "cache-b", 2), Ok(()));
    // A worker that planned its copies before retirement must not execute them.
    assert!(peer
        .write_copies(1, &planned, &[])
        .unwrap_err()
        .contains("retired"));
}

#[test]
fn conflicting_metadata_for_the_same_cache_identity_is_still_rejected() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    register(&peer, "cache-a", "127.0.0.1:41001", 42002);
    assert!(peer
        .state()
        .rooms
        .failure(1)
        .unwrap()
        .contains("conflicting registration"));
    assert!(preallocate(&peer, "cache-a", 2)
        .unwrap_err()
        .contains("unregistered"));
}

#[test]
fn cancellation_survives_the_unclaimed_ttl_until_its_cache_is_retired() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
    peer.drop_unclaimed(Duration::ZERO);
    assert_eq!(peer.state().rooms.get(1), None);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    assert!(!peer.state().destinations.contains_key(&1));
    assert!(peer.state().cancelled.contains_key(&1));
    register(&peer, "cache-b", "127.0.0.1:41001", 42001);
    assert!(peer.state().cancelled.is_empty());
    assert!(preallocate(&peer, "cache-a", 1).is_err());
    assert_eq!(preallocate(&peer, "cache-b", 2), Ok(()));
}

#[test]
fn a_cancel_before_any_manifest_binds_to_a_late_cache_identity() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    peer.state().cancel_room(1, None);
    peer.drop_unclaimed(Duration::ZERO);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    assert!(!peer.state().destinations.contains_key(&1));
    register(&peer, "cache-b", "127.0.0.1:41001", 42001);
    assert!(peer.state().cancelled.is_empty());
}

#[test]
fn a_cancelled_room_stays_closed_until_every_decode_cache_retires() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let register_rank = |cache, session, port, rank| {
        let mut frames = registration(cache, session, port);
        frames[6] = Bytes::from("2");
        frames[7] = Bytes::from(format!("{rank}"));
        peer.plan_registration(&frames)
            .expect("valid TP registration");
        peer.handle_registration(&frames);
    };
    register_rank("cache-a", "127.0.0.1:41001", 42001, 0);
    register_rank("cache-b", "127.0.0.1:41002", 42002, 1);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    assert_eq!(preallocate(&peer, "cache-b", 1), Ok(()));
    peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
    peer.drop_unclaimed(Duration::ZERO);
    register_rank("next-a", "127.0.0.1:41001", 42001, 0);
    assert!(peer.state().cancelled.contains_key(&1));
    assert_eq!(preallocate(&peer, "cache-b", 1), Ok(()));
    assert!(!peer.state().destinations.contains_key(&1));
    register_rank("next-b", "127.0.0.1:41002", 42002, 1);
    assert!(peer.state().cancelled.is_empty());
    assert!(preallocate(&peer, "cache-a", 1).is_err());
    assert!(preallocate(&peer, "cache-b", 1).is_err());
}

#[test]
fn replacement_waits_for_its_writer_without_blocking_other_registrations() {
    let native = NativeLibrary::new();
    let peer = Arc::new(shared(&native));
    let source = Arc::new(vec![73u8; 32]);
    let destination = Arc::new(vec![0u8; 32]);
    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(destination.as_ptr() as usize, destination.len())
        .unwrap();
    let session = receiver.session_id();
    register(&peer, "old-cache", session, 42001);
    preallocate(&peer, "old-cache", 1).unwrap();
    let old = peer
        .plan_registration(&registration("old-cache", session, 42001))
        .unwrap();
    native.block_writes();
    let writer = {
        let peer = peer.clone();
        let source = source.clone();
        let destination = destination.clone();
        let old = old.clone();
        thread::spawn(move || {
            peer.write_copies(
                1,
                &old,
                &[Copy::Spans {
                    sources: vec![source.as_ptr() as u64],
                    destinations: vec![destination.as_ptr() as u64],
                    lengths: vec![32],
                }],
            )
        })
    };
    assert!(native.wait_write_entered(Duration::from_secs(2)));
    let (incoming, received) = mpsc::channel();
    let replies = crate::net::Sockets::start("127.0.0.1", incoming).unwrap();
    register(&peer, "new-cache", session, replies.port());
    // The replacement cannot publish while the old write is inside native I/O.
    assert!(preallocate(&peer, "new-cache", 2).is_err());
    preallocate(&peer, "old-cache", 3).unwrap();
    register(&peer, "independent-cache", "127.0.0.1:41003", 42003);
    preallocate(&peer, "independent-cache", 4).unwrap();
    // Cancellation of a deferred cache is processed before activation. Its
    // queued manifest must not revive the cancelled room after replacement.
    peer.handle_cancellation(&wire::cancellation_frames(2, "new-cache"));
    // The replacement is not acknowledged before it is installed: the first
    // reply is the cancellation's.
    let ack = received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        wire::cancellation_ack(&ack).unwrap(),
        (2, "new-cache".to_owned(), 0)
    );
    let manifest = wire::preallocation_frames(2, "new-cache", Some(b"{}"));
    peer.handle_preallocation(&manifest);
    native.release_writes();
    writer.join().unwrap().unwrap();
    assert_eq!(*destination, *source);
    assert!(received.recv_timeout(Duration::from_millis(200)).is_err());
    peer.flush_registrations();
    let ack = received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        wire::registration_ack(&ack),
        Ok((7, "new-cache".to_owned(), 0))
    );
    assert!(peer
        .write_copies(1, &old, &[])
        .unwrap_err()
        .contains("retired"));
    assert!(preallocate(&peer, "old-cache", 5).is_err());
    preallocate(&peer, "new-cache", 6).unwrap();
    assert!(!peer.state().destinations.contains_key(&2));
    preallocate(&peer, "independent-cache", 7).unwrap();
}

/// A Prefill rank under deferred decode allocation, driven as the event loop
/// and the control socket drive it; and a Decode rank's control socket with
/// what arrives there.
fn deferred_allocation_peer(
    native: &NativeLibrary,
    bootstrap_timeout: Duration,
) -> (PrefillPeer, PrefillOutbox, Mesh, Group) {
    let mut shared = shared(native);
    shared.deferred = true;
    // What it counts lands in the native library's directory (`timeouts`).
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: native.path().parent().map(std::path::Path::to_path_buf),
        relay_endpoint: None,
    })
    .unwrap();
    shared.metrics = Some(Arc::new(ts_metrics::KvTransferMetrics::new(
        &exporter, "m", "",
    )));
    let shared = Arc::new(shared);
    let listener = ts_collective::Listener::bind("127.0.0.1").unwrap();
    let address = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[address], Duration::from_secs(2)).unwrap();
    (
        PrefillPeer {
            shared: shared.clone(),
            stop: Arc::new(AtomicBool::new(false)),
            bootstrap_timeout,
            order: Vec::new(),
            senders: HashMap::new(),
            active_rooms: HashMap::new(),
            stall_logged_at: None,
            drain_logged_at: None,
            timeout_logged: false,
        },
        PrefillOutbox {
            shared,
            queues: Arc::new(WorkerQueues::Unpaced(Vec::new())),
            staged: Staged::default(),
            armed_steps: Arc::new(Mutex::new(0)),
        },
        mesh,
        Group::new(0, vec![0], 0).unwrap(),
    )
}

fn decode_socket() -> (crate::net::Sockets, mpsc::Receiver<Vec<Bytes>>) {
    let (incoming, received) = mpsc::channel();
    (
        crate::net::Sockets::start("127.0.0.1", incoming).unwrap(),
        received,
    )
}

/// The next message other than a registration acknowledgment that a Decode
/// rank's socket receives within `timeout`.
fn next_status(received: &mpsc::Receiver<Vec<Bytes>>, timeout: Duration) -> Option<Vec<Bytes>> {
    let deadline = Instant::now() + timeout;
    loop {
        let frames = received
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .ok()?;
        if !wire::is_registration_ack(&frames) {
            return Some(frames);
        }
    }
}

/// The next status a Decode rank's socket receives.
fn status(received: &mpsc::Receiver<Vec<Bytes>>) -> (u64, TransferPoll) {
    let frames = next_status(received, Duration::from_secs(3)).expect("a status message");
    let message = StatusMessage::from_frames(&frames).unwrap();
    (message.room, message.status)
}

/// The answer to an announcement of `room` by `cache`. An identical answer
/// still on its way out stands for the new one, so the announcement is
/// repeated, as a heartbeat repeats it, until an answer arrives.
fn announce_until_answered(
    peer: &PrefillPeer,
    received: &mpsc::Receiver<Vec<Bytes>>,
    room: u64,
    cache: &str,
) -> (u64, TransferPoll) {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        peer.shared.handle(&wire::announce_frames(room, cache));
        if let Some(frames) = next_status(received, Duration::from_millis(50)) {
            let message = StatusMessage::from_frames(&frames).unwrap();
            return (message.room, message.status);
        }
        assert!(Instant::now() < deadline, "the announcement got no answer");
    }
}

/// The transfer timeouts the metrics of `deferred_allocation_peer` counted, by
/// stage: the series of the Prometheus multiprocess file they write (a used
/// length, then per series its key's length, the key padded to 8 bytes, its
/// value and a timestamp).
fn timeouts(native: &NativeLibrary) -> Vec<(String, f64)> {
    let file = native
        .path()
        .with_file_name(format!("counter_{}.db", std::process::id()));
    let Ok(bytes) = std::fs::read(file) else {
        return Vec::new();
    };
    let used = i32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize;
    let mut stages = Vec::new();
    let mut at = 8;
    while at < used {
        let length = i32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let key: serde_json::Value =
            serde_json::from_slice(&bytes[at + 4..at + 4 + length]).unwrap();
        at += 4 + length + (8 - (length + 4) % 8);
        if let Some(stage) = key[2]["stage"].as_str() {
            let count = f64::from_ne_bytes(bytes[at..at + 8].try_into().unwrap());
            stages.push((stage.to_owned(), count));
        }
        at += 16;
    }
    stages.sort_by(|a, b| a.0.cmp(&b.0));
    stages
}

fn room(room: u64) -> BootstrapInfo {
    BootstrapInfo {
        host: "127.0.0.1".to_owned(),
        port: 1,
        room,
    }
}

#[test]
fn a_deferred_destination_is_granted_after_the_pages_held_notice_and_manifest() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());

    peer.register("r", &room(7)).unwrap();
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    peer.shared.handle(&wire::announce_frames(7, "cache-a"));
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    // The announcement is answered only once the prompt holds its pages,
    // and a manifest before that is refused: the room fails on both sides.
    assert!(next_status(&received, Duration::from_millis(100)).is_none());
    assert!(preallocate(&peer.shared, "cache-a", 7)
        .unwrap_err()
        .contains("does not hold its pages"));

    // The plan carrying the prompt's last chunk goes to the device; a
    // request this rank does not track is skipped.
    outbox.mark_pages_held(&["r".to_owned(), "unknown".to_owned()]);
    assert_eq!(status(&received), (7, TransferPoll::Bootstrapped));
    // Told once: the mark again sends nothing.
    outbox.mark_pages_held(&["r".to_owned()]);
    assert!(next_status(&received, Duration::from_millis(100)).is_none());
    // Every announcement is answered: a repeated one, again.
    assert_eq!(
        announce_until_answered(&peer, &received, 7, "cache-a"),
        (7, TransferPoll::Bootstrapped)
    );

    assert_eq!(preallocate(&peer.shared, "cache-a", 7), Ok(()));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [PdEvent::DestinationReady("r".to_owned())]
    );
}

#[test]
fn an_announcement_before_its_request_waits_for_it_and_expires_unclaimed() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    peer.shared.handle(&wire::announce_frames(7, "cache-a"));
    peer.shared.handle(&wire::announce_frames(8, "cache-a"));
    // Room 7's request arrives and claims its announcement.
    peer.register("r", &room(7)).unwrap();
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    // Room 8's never does: its Decode rank is told, and the room stays
    // failed for a later announcement or manifest.
    peer.shared.drop_unclaimed(Duration::ZERO);
    assert_eq!(status(&received), (8, TransferPoll::Failed));
    assert_eq!(
        announce_until_answered(&peer, &received, 8, "cache-a"),
        (8, TransferPoll::Failed)
    );
    let state = peer.shared.state();
    assert!(!state.announced.contains_key(&8));
    assert!(state.announced.contains_key(&7));
}

#[test]
fn a_manifest_for_a_room_that_was_not_announced_fails_the_request() {
    // A Decode rank that does not know the order (an older build, a stale
    // route) pre-allocates at once.
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    peer.register("r", &room(7)).unwrap();
    let manifest = serde_json::json!({"groups": [
        {"group_id": "history", "block_ids": [1]},
        {"group_id": "state", "block_ids": [2]}],
        "prefix_len": 0, "prompt_len": 2, "state_prefix_cached": false})
    .to_string();
    peer.shared.handle(&wire::preallocation_frames(
        7,
        "cache-a",
        Some(manifest.as_bytes()),
    ));
    assert_eq!(status(&received), (7, TransferPoll::Failed));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [
            PdEvent::Failed("r".to_owned()),
            PdEvent::Stopped("r".to_owned())
        ]
    );
}

#[test]
fn a_request_holding_its_pages_times_out_from_then_and_its_announcer_is_told() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_millis(150));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    peer.register("r", &room(7)).unwrap();
    peer.shared.handle(&wire::announce_frames(7, "cache-a"));
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    // While the prompt computes nothing times out here.
    thread::sleep(Duration::from_millis(300));
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    // From the moment it holds its pages its Decode node has the bootstrap
    // timeout to allocate, announced again or not.
    outbox.mark_pages_held(&["r".to_owned()]);
    assert_eq!(status(&received), (7, TransferPoll::Bootstrapped));
    thread::sleep(Duration::from_millis(300));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [
            PdEvent::Failed("r".to_owned()),
            PdEvent::Stopped("r".to_owned())
        ]
    );
    assert_eq!(status(&received), (7, TransferPoll::Failed));
    assert_eq!(timeouts(&native), [("bootstrapping".to_owned(), 1.0)]);
}

#[test]
fn an_early_rank_answers_an_announcement_at_once() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, received) = decode_socket();
    register(&peer, "cache-a", "127.0.0.1:41001", decode.port());
    peer.handle(&wire::announce_frames(7, "cache-a"));
    assert_eq!(status(&received), (7, TransferPoll::Bootstrapped));
    assert!(peer.state().announced.is_empty());
    assert_eq!(preallocate(&peer, "cache-a", 7), Ok(()));
}

#[test]
fn an_announcement_of_a_room_that_ended_binds_its_tombstone_to_the_cache() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, _mesh, _group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    // The request ends here before its Decode rank announced it: nothing
    // says yet which cache the room's tombstone may retire with.
    peer.register("r", &room(7)).unwrap();
    peer.cancel("r");
    assert!(peer.shared.state().cancelled[&7].is_empty());
    peer.shared.handle(&wire::announce_frames(7, "cache-a"));
    assert_eq!(status(&received), (7, TransferPoll::Failed));
    assert!(peer.shared.state().cancelled[&7].contains("cache-a"));
    // The cache is replaced at the same control socket: the tombstone goes.
    register(&peer.shared, "cache-b", "127.0.0.1:41002", decode.port());
    assert!(!peer.shared.state().cancelled.contains_key(&7));
}

#[test]
fn an_unannounced_request_times_out_only_after_it_holds_its_pages() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_millis(150));
    register(&peer.shared, "cache-a", "127.0.0.1:41001", 42001);
    peer.register("r", &room(7)).unwrap();
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    thread::sleep(Duration::from_millis(300));
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    outbox.mark_pages_held(&["r".to_owned()]);
    thread::sleep(Duration::from_millis(300));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [
            PdEvent::Failed("r".to_owned()),
            PdEvent::Stopped("r".to_owned())
        ]
    );
    assert_eq!(timeouts(&native), [("bootstrapping".to_owned(), 1.0)]);
}

#[test]
fn an_announcement_after_the_prompt_holds_its_pages_gets_its_notice_at_once() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    peer.register("r", &room(7)).unwrap();
    outbox.mark_pages_held(&["r".to_owned()]);
    assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);

    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    assert_eq!(
        announce_until_answered(&peer, &received, 7, "cache-a"),
        (7, TransferPoll::Bootstrapped)
    );
    assert_eq!(preallocate(&peer.shared, "cache-a", 7), Ok(()));
    assert_eq!(
        peer.poll(&mut mesh, &group).unwrap(),
        [PdEvent::DestinationReady("r".to_owned())]
    );
}

#[test]
fn a_request_waiting_for_its_destination_is_reported_after_the_stall_interval() {
    use std::{io::Read, os::unix::net::UnixStream};
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, _received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    for (rid, number) in [("computing", 1), ("waiting", 2)] {
        peer.register(rid, &room(number)).unwrap();
    }
    outbox.mark_pages_held(&["waiting".to_owned()]);
    *peer.shared.state().pages_held.get_mut(&2).unwrap() -= BOOTSTRAP_STALL;
    let (writer, mut reader) = UnixStream::pair().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(move || writer.try_clone().unwrap())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        assert_eq!(peer.poll(&mut mesh, &group).unwrap(), []);
    });
    let mut log = String::new();
    reader.read_to_string(&mut log).unwrap();
    assert!(
        log.contains("WARN")
            && log.contains("waiting for their decode allocation")
            && log.contains("waiting(room=2"),
        "{log}"
    );
    assert!(!log.contains("computing(room=1"), "{log}");
}

#[test]
fn an_installed_registration_is_acknowledged_to_its_decode_rank() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, acknowledgments) = decode_socket();
    peer.handle_registration(&registration("cache-a", "127.0.0.1:41001", decode.port()));
    let ack = acknowledgments
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        wire::registration_ack(&ack),
        Ok((7, "cache-a".to_owned(), 0))
    );
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    // An older Decode rank's nine frames install without an acknowledgment.
    let (old_decode, unacknowledged) = decode_socket();
    let legacy = registration("cache-b", "127.0.0.1:41002", old_decode.port());
    peer.handle_registration(&legacy[..9]);
    assert_eq!(preallocate(&peer, "cache-b", 2), Ok(()));
    assert!(unacknowledged
        .recv_timeout(Duration::from_millis(300))
        .is_err());
}

#[test]
fn a_rejected_registration_tells_its_decode_rank_why() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, replies) = decode_socket();
    let frames = wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        "127.0.0.1:41001",
        "cache-a",
        0x2000,
        b"not a layout",
        1,
        0,
        7,
    );
    peer.handle_registration(&frames);
    let reply = replies.recv_timeout(Duration::from_secs(5)).unwrap();
    let (id, cache_id, rank, reason) = wire::registration_reject(&reply).unwrap();
    assert_eq!((id, cache_id.as_str(), rank), (7, "cache-a", 0));
    assert!(!reason.is_empty());
    assert!(preallocate(&peer, "cache-a", 1)
        .unwrap_err()
        .contains("unregistered"));
}

#[test]
fn an_identical_registration_is_acknowledged_while_its_cache_is_written() {
    let native = NativeLibrary::new();
    let peer = Arc::new(shared(&native));
    let source = Arc::new(vec![73u8; 32]);
    let destination = Arc::new(vec![0u8; 32]);
    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(destination.as_ptr() as usize, destination.len())
        .unwrap();
    let session = receiver.session_id();
    let (decode, replies) = decode_socket();
    let frames = registration("cache-a", session, decode.port());
    peer.handle_registration(&frames);
    let ack = replies.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        wire::registration_ack(&ack),
        Ok((7, "cache-a".to_owned(), 0))
    );
    preallocate(&peer, "cache-a", 1).unwrap();
    let installed = peer.plan_registration(&frames).unwrap();
    native.block_writes();
    let writer = {
        let peer = peer.clone();
        let source = source.clone();
        let destination = destination.clone();
        thread::spawn(move || {
            peer.write_copies(
                1,
                &installed,
                &[Copy::Spans {
                    sources: vec![source.as_ptr() as u64],
                    destinations: vec![destination.as_ptr() as u64],
                    lengths: vec![32],
                }],
            )
        })
    };
    assert!(native.wait_write_entered(Duration::from_secs(2)));
    // The same cache registers again, as after a route change, while one of
    // its writes is inside native I/O: nothing is replaced, so nothing waits.
    let mut again = frames.clone();
    again[9] = Bytes::from_static(b"8");
    peer.handle_registration(&again);
    let ack = replies.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(
        wire::registration_ack(&ack),
        Ok((8, "cache-a".to_owned(), 0))
    );
    preallocate(&peer, "cache-a", 2).unwrap();
    native.release_writes();
    writer.join().unwrap().unwrap();
    assert_eq!(*destination, *source);
}

const PACED_PAGE_BYTES: usize = 262_144; // 256 KiB (meets INCAST_MIN_BYTES)

fn paced_sharded_contract(base: Option<u64>, shard_count: i64, page_count: i64) -> String {
    let mut value = serde_json::json!({
        "plan": {
            "prefix_granularity": 2,
            "lcm_block_bytes": PACED_PAGE_BYTES,
            "num_lcm_blocks": page_count - 1,
            "groups": [
                {"group_id": "history", "cache_blocks_per_lcm_block": 1, "page_count": page_count}
            ],
            "planes": [
                {"plane_id": "p0", "bytes_per_lcm_block": PACED_PAGE_BYTES, "arena_offset_bytes": 0}
            ],
            "fields": [
                {"group_id": "history", "field_id": "layer.0.kv", "plane_id": "p0",
                 "shape": [PACED_PAGE_BYTES / 2], "dtype": "bfloat16", "field_offset_bytes": 0,
                 "page_stride_bytes": PACED_PAGE_BYTES}
            ],
            "resident_block_bytes": null
        },
        "group_specs": [
            {"group_id": "history", "attn_kind": "full_history", "rows_per_page": 2,
             "entry_stride_tokens": 1, "sliding_window_tokens": null, "replayable": false,
             "transfer_policy": "full_suffix", "shard_count": shard_count}
        ],
        "transfer_schema": { "fields": [] },
        "field_addresses": null
    });
    if let Some(base) = base {
        value["field_addresses"] = serde_json::json!({ "layer.0.kv": base });
    }
    value.to_string()
}

fn paced_head_contract(base: Option<u64>, local_heads: i64, global_heads: i64) -> String {
    let page_bytes = local_heads as usize * PACED_PAGE_BYTES;
    let mut value = serde_json::json!({
        "plan": {
            "prefix_granularity": 2,
            "lcm_block_bytes": page_bytes,
            "num_lcm_blocks": 2,
            "groups": [
                {"group_id": "history", "cache_blocks_per_lcm_block": 1, "page_count": 3}
            ],
            "planes": [
                {"plane_id": "p0", "bytes_per_lcm_block": page_bytes, "arena_offset_bytes": 0}
            ],
            "fields": [
                {"group_id": "history", "field_id": "layer.0.kv", "plane_id": "p0",
                 "shape": [local_heads, PACED_PAGE_BYTES / 2], "dtype": "bfloat16",
                 "field_offset_bytes": 0, "page_stride_bytes": page_bytes}
            ],
            "resident_block_bytes": null
        },
        "group_specs": [
            {"group_id": "history", "attn_kind": "full_history", "rows_per_page": 2,
             "entry_stride_tokens": 1, "sliding_window_tokens": null, "replayable": false,
             "transfer_policy": "full_suffix", "shard_count": 1}
        ],
        "transfer_schema": {
            "fields": [
                {"field_id": "layer.0.kv", "partition": {"axis": 0, "global_extent": global_heads, "global_parts": []}}
            ]
        },
        "field_addresses": null
    });
    if let Some(base) = base {
        value["field_addresses"] = serde_json::json!({ "layer.0.kv": base });
    }
    value.to_string()
}

fn start_paced_worker(
    native: &NativeLibrary,
    local_wire: &str,
    remote_wire: &str,
    arena_base: u64,
    tp_size: i64,
    tp_rank: i64,
    incast: IncastConfig,
) -> (
    Arc<Shared>,
    PrefillOutbox,
    Arc<TransferQueue<QueuedChunk>>,
    thread::JoinHandle<()>,
) {
    let (incoming, _received) = mpsc::channel();
    let transport = Transport::start(
        &PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: vec![],
            engine_rank: 0,
            metrics: None,
        },
        incoming,
    )
    .unwrap();
    let queue = Arc::new(TransferQueue::new());
    let shared = Arc::new(Shared {
        transport,
        layout: PrefillLayout {
            local: Contract::from_wire(local_wire.as_bytes()).unwrap(),
            wire: Contract::from_wire(remote_wire.as_bytes()).unwrap(),
            arena_base,
            tp_size,
            tp_rank,
            pp_rank: 0,
            fields_by_stage: vec![vec!["layer.0.kv".to_owned()]],
        },
        state: Mutex::new(State::default()),
        status_rank: 0,
        failed_session_ttl: Duration::from_secs(30),
        metrics: None,
        layerwise: None,
        deferred: false,
        interval_fields: vec![],
        metadata_ready: Condvar::new(),
        incast,
        transfer_queues: vec![Arc::downgrade(&queue)],
    });
    let worker_queues = Arc::new(WorkerQueues::Paced(vec![queue.clone()]));
    let worker = {
        let shared = shared.clone();
        let queue = queue.clone();
        thread::spawn(move || shared.run_paced_worker(&queue))
    };
    let outbox = PrefillOutbox {
        shared: shared.clone(),
        queues: worker_queues,
        staged: Staged::default(),
        armed_steps: Arc::new(Mutex::new(0)),
    };
    (shared, outbox, queue, worker)
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    pred()
}

fn single_group_manifest(block_ids: &[i64], prompt_len: i64) -> Arc<Manifest> {
    let json = serde_json::json!({
        "groups": [{"group_id": "history", "block_ids": block_ids}],
        "prefix_len": 0,
        "prompt_len": prompt_len,
        "state_prefix_cached": false
    })
    .to_string();
    Arc::new(Manifest::from_wire(json.as_bytes()).unwrap())
}

fn preallocate_history(peer: &Shared, cache: &str, room: u64, block_ids: &[i64], prompt_len: i64) {
    let manifest = serde_json::json!({
        "groups": [{"group_id": "history", "block_ids": block_ids}],
        "prefix_len": 0,
        "prompt_len": prompt_len,
        "state_prefix_cached": false
    })
    .to_string();
    peer.accept_preallocation(
        room,
        cache,
        &wire::preallocation_frames(room, cache, Some(manifest.as_bytes())),
    )
    .unwrap();
}

#[test]
fn paced_full_transfer_does_not_head_of_line_block_ready_room() {
    let native = NativeLibrary::new();
    // TP8 KVP8 (shard_count=8), rank 7 owns virtual block 8 -> local source page 1:
    // - room 0 -> slot = (7 + 0) % 8 = 7 -> deferred 350ms
    // - room 1 -> slot = (7 + 1) % 8 = 0 -> immediate (0ms)
    let mut source = vec![0u8; 9 * PACED_PAGE_BYTES];
    source[PACED_PAGE_BYTES..2 * PACED_PAGE_BYTES].fill(0x5A);
    let dest = vec![0u8; 9 * PACED_PAGE_BYTES];
    let src_base = source.as_ptr() as u64;
    let dst_base = dest.as_ptr() as u64;

    let p_local = paced_sharded_contract(Some(src_base), 8, 9);
    let p_wire = paced_sharded_contract(None, 8, 9);
    let d_wire = paced_sharded_contract(Some(dst_base), 1, 9);
    let incast = IncastConfig {
        pace_gbytes_per_sec: 100.0,
        min_stagger_us: 50_000,
    };
    let (peer, outbox, queue, worker) =
        start_paced_worker(&native, &p_local, &p_wire, src_base, 8, 7, incast);

    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(dest.as_ptr() as usize, dest.len())
        .unwrap();
    let (decode, received) = decode_socket();
    let reg = wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        receiver.session_id(),
        "cache-a",
        dst_base,
        d_wire.as_bytes(),
        1,
        0,
        7,
    );
    peer.handle_registration(&reg);
    let _ = received.recv_timeout(Duration::from_secs(2)).unwrap();

    // Room 0 lands on dst page 8 (deferred 350ms); Room 1 lands on dst page 7 (slot 0, immediate).
    preallocate_history(&peer, "cache-a", 0, &[1, 2, 3, 4, 5, 6, 7, 8], 16);
    preallocate_history(&peer, "cache-a", 1, &[1, 2, 3, 4, 5, 6, 8, 7], 16);
    let m0 = single_group_manifest(&[1, 2, 3, 4, 5, 6, 7, 8], 16);
    let m1 = single_group_manifest(&[1, 2, 3, 4, 5, 6, 7, 8], 16);

    let started = Instant::now();
    outbox.send("r0", 0, 11, None, Some(m0));
    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));
    outbox.send("r1", 1, 22, None, Some(m1));

    // Room 1 (slot 0) must finish promptly without waiting for Room 0's 350ms stagger.
    assert_eq!(status(&received), (1, TransferPoll::Success));
    let r1_elapsed = started.elapsed();
    assert!(
        r1_elapsed < Duration::from_millis(250),
        "ready room 1 waited {r1_elapsed:?} behind deferred room 0"
    );
    assert!(dest[7 * PACED_PAGE_BYTES..8 * PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x5A));

    // Room 0 finishes once its 350ms deadline arrives.
    assert_eq!(status(&received), (0, TransferPoll::Success));
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "deferred room 0 completed too early: {:?}",
        started.elapsed()
    );
    assert!(dest[8 * PACED_PAGE_BYTES..9 * PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x5A));
    assert!(wait_until(Duration::from_secs(1), || {
        peer.state().pending_chunks.is_empty()
    }));

    drop(outbox);
    worker.join().unwrap();
}

#[test]
fn cancelling_deferred_full_transfer_acknowledges_immediately_without_writing() {
    let native = NativeLibrary::new();
    let mut source = vec![0u8; 9 * PACED_PAGE_BYTES];
    source[PACED_PAGE_BYTES..2 * PACED_PAGE_BYTES].fill(0xA5);
    let dest = vec![0u8; 9 * PACED_PAGE_BYTES];
    let src_base = source.as_ptr() as u64;
    let dst_base = dest.as_ptr() as u64;

    let p_local = paced_sharded_contract(Some(src_base), 8, 9);
    let p_wire = paced_sharded_contract(None, 8, 9);
    let d_wire = paced_sharded_contract(Some(dst_base), 1, 9);
    let incast = IncastConfig {
        pace_gbytes_per_sec: 100.0,
        min_stagger_us: 50_000, // slot 7 -> 350ms
    };
    let (peer, outbox, queue, worker) =
        start_paced_worker(&native, &p_local, &p_wire, src_base, 8, 7, incast);

    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(dest.as_ptr() as usize, dest.len())
        .unwrap();
    let (decode, received) = decode_socket();
    let reg = wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        receiver.session_id(),
        "cache-a",
        dst_base,
        d_wire.as_bytes(),
        1,
        0,
        7,
    );
    peer.handle_registration(&reg);
    let _ = received.recv_timeout(Duration::from_secs(2)).unwrap();

    preallocate_history(&peer, "cache-a", 0, &[1, 2, 3, 4, 5, 6, 7, 8], 16);
    outbox.send(
        "r0",
        0,
        11,
        None,
        Some(single_group_manifest(&[1, 2, 3, 4, 5, 6, 7, 8], 16)),
    );
    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));

    let cancelled_at = Instant::now();
    peer.handle_cancellation(&wire::cancellation_frames(0, "cache-a"));
    peer.flush_cancellations();

    // Must evict from the delay heap and acknowledge immediately without waiting 350ms.
    let mut saw_ack = false;
    while !saw_ack {
        let frames = received.recv_timeout(Duration::from_millis(250)).unwrap();
        if let Ok(ack) = wire::cancellation_ack(&frames) {
            assert_eq!(ack, (0, "cache-a".to_owned(), 0));
            saw_ack = true;
        } else {
            let msg = StatusMessage::from_frames(&frames).unwrap();
            assert_eq!((msg.room, msg.status), (0, TransferPoll::Failed));
        }
    }
    assert!(cancelled_at.elapsed() < Duration::from_millis(250));
    assert!(peer.state().pending_chunks.is_empty());
    assert_eq!(queue.delayed_len(), 0);

    // Synchronously drain and stop the worker, then confirm zero bytes were written.
    drop(outbox);
    worker.join().unwrap();
    assert!(dest.iter().all(|&b| b == 0));
}

#[test]
fn multi_destination_prepared_full_succeeds_and_fails_fast_on_session_failure() {
    let native = NativeLibrary::new();
    // Non-divisible head-partitioned TP8 -> TP3 (global_heads=24, P local=3, D local=8).
    // Prefill rank 2 owns heads [6..9):
    // - Decode rank 0 ([0..8)) gets heads [6..8) (2 heads = 512 KiB), sender_index=2, sender_count=3
    // - Decode rank 1 ([8..16)) gets head  [8..9) (1 head  = 256 KiB), sender_index=0, sender_count=4
    // For room 7 and room 19:
    // - Decode rank 0: slot = (2 + 7) % 3 = 0 -> writes immediately
    // - Decode rank 1: slot = (0 + 7) % 4 = 3 -> deferred 150ms
    let p_page_bytes = 3 * PACED_PAGE_BYTES;
    let d_page_bytes = 8 * PACED_PAGE_BYTES;
    let mut source = vec![0u8; 3 * p_page_bytes];
    // Page 1 (block 1): mark heads 0,1 (for D0) with 0x11 and head 2 (for D1) with 0x22.
    source[p_page_bytes..p_page_bytes + 2 * PACED_PAGE_BYTES].fill(0x11);
    source[p_page_bytes + 2 * PACED_PAGE_BYTES..2 * p_page_bytes].fill(0x22);
    // Page 2 (block 2): mark heads 0,1 with 0x33 and head 2 with 0x44.
    source[2 * p_page_bytes..2 * p_page_bytes + 2 * PACED_PAGE_BYTES].fill(0x33);
    source[2 * p_page_bytes + 2 * PACED_PAGE_BYTES..3 * p_page_bytes].fill(0x44);

    let dest_d0 = vec![0u8; 3 * d_page_bytes];
    let dest_d1 = vec![0u8; 3 * d_page_bytes];
    let src_base = source.as_ptr() as u64;
    let d0_base = dest_d0.as_ptr() as u64;
    let d1_base = dest_d1.as_ptr() as u64;

    let p_local = paced_head_contract(Some(src_base), 3, 24);
    let p_wire = paced_head_contract(None, 3, 24);
    let d0_wire = paced_head_contract(Some(d0_base), 8, 24);
    let d1_wire = paced_head_contract(Some(d1_base), 8, 24);
    let incast = IncastConfig {
        pace_gbytes_per_sec: 100.0,
        min_stagger_us: 50_000, // slot 3 -> 150ms
    };
    let (peer, outbox, queue, worker) =
        start_paced_worker(&native, &p_local, &p_wire, src_base, 8, 2, incast);

    let recv_d0 =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    let recv_d1 =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    recv_d0
        .register(dest_d0.as_ptr() as usize, dest_d0.len())
        .unwrap();
    recv_d1
        .register(dest_d1.as_ptr() as usize, dest_d1.len())
        .unwrap();

    let (sock_d0, rx_d0) = decode_socket();
    let (sock_d1, rx_d1) = decode_socket();
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        sock_d0.port(),
        recv_d0.session_id(),
        "cache-d0",
        d0_base,
        d0_wire.as_bytes(),
        3,
        0,
        7,
    ));
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        sock_d1.port(),
        recv_d1.session_id(),
        "cache-d1",
        d1_base,
        d1_wire.as_bytes(),
        3,
        1,
        8,
    ));
    let _ = rx_d0.recv_timeout(Duration::from_secs(2)).unwrap();
    let _ = rx_d1.recv_timeout(Duration::from_secs(2)).unwrap();

    // Part A: room 7 (block 1) writes D0 immediately, defers D1 150ms, then reports Success to both.
    preallocate_history(&peer, "cache-d0", 7, &[1], 2);
    preallocate_history(&peer, "cache-d1", 7, &[1], 2);
    outbox.send("r7", 7, 101, None, Some(single_group_manifest(&[1], 2)));

    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));
    // D0 page 1 heads 6..8 already received 0x11, D1 has not been written yet, and no Success yet.
    assert!(
        dest_d0[d_page_bytes + 6 * PACED_PAGE_BYTES..d_page_bytes + 8 * PACED_PAGE_BYTES]
            .iter()
            .all(|&b| b == 0x11)
    );
    assert!(dest_d1[d_page_bytes..d_page_bytes + PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0));
    assert!(rx_d0.try_recv().is_err());

    assert_eq!(status(&rx_d0), (7, TransferPoll::Success));
    assert_eq!(status(&rx_d1), (7, TransferPoll::Success));
    assert!(dest_d1[d_page_bytes..d_page_bytes + PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x22));

    // Part B: room 19 (block 2) writes D0 immediately and defers D1; while D1 waits, D1's session fails.
    // On resume, `transfer_prepared_full` must fail fast without writing D1 or marking `uncertain`.
    preallocate_history(&peer, "cache-d0", 19, &[2], 2);
    preallocate_history(&peer, "cache-d1", 19, &[2], 2);
    outbox.send("r19", 19, 202, None, Some(single_group_manifest(&[2], 2)));

    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));
    assert!(dest_d0
        [2 * d_page_bytes + 6 * PACED_PAGE_BYTES..2 * d_page_bytes + 8 * PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x33));
    peer.mark_session_failed("cache-d1");

    assert_eq!(status(&rx_d0), (19, TransferPoll::Failed));
    assert_eq!(status(&rx_d1), (19, TransferPoll::Failed));
    assert!(dest_d1[2 * d_page_bytes..3 * d_page_bytes]
        .iter()
        .all(|&b| b == 0));
    assert!(!peer.state().uncertain.contains(&19));
    assert!(wait_until(Duration::from_secs(1), || {
        peer.state().pending_chunks.is_empty()
    }));

    drop(outbox);
    worker.join().unwrap();
}

#[test]
fn cache_replacement_during_deferred_transfer_completes_without_waiting_for_stagger() {
    let native = NativeLibrary::new();
    let mut source = vec![0u8; 9 * PACED_PAGE_BYTES];
    source[PACED_PAGE_BYTES..2 * PACED_PAGE_BYTES].fill(0x7E);
    let dest_a = vec![0u8; 9 * PACED_PAGE_BYTES];
    let dest_b = vec![0u8; 9 * PACED_PAGE_BYTES];
    let src_base = source.as_ptr() as u64;
    let dst_a_base = dest_a.as_ptr() as u64;
    let dst_b_base = dest_b.as_ptr() as u64;

    let p_local = paced_sharded_contract(Some(src_base), 8, 9);
    let p_wire = paced_sharded_contract(None, 8, 9);
    let d_a_wire = paced_sharded_contract(Some(dst_a_base), 1, 9);
    let d_b_wire = paced_sharded_contract(Some(dst_b_base), 1, 9);
    let incast = IncastConfig {
        pace_gbytes_per_sec: 100.0,
        min_stagger_us: 50_000, // slot 7 -> 350ms
    };
    let (peer, outbox, queue, worker) =
        start_paced_worker(&native, &p_local, &p_wire, src_base, 8, 7, incast);

    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(dest_a.as_ptr() as usize, dest_a.len())
        .unwrap();
    receiver
        .register(dest_b.as_ptr() as usize, dest_b.len())
        .unwrap();

    let (decode, received) = decode_socket();
    let session = receiver.session_id();
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        session,
        "cache-a",
        dst_a_base,
        d_a_wire.as_bytes(),
        1,
        0,
        7,
    ));
    let _ = received.recv_timeout(Duration::from_secs(2)).unwrap();

    // Room 0 (slot 7 -> 350ms) sits in `delayed` pointing at `cache-a`.
    preallocate_history(&peer, "cache-a", 0, &[1, 2, 3, 4, 5, 6, 7, 8], 16);
    outbox.send(
        "r0",
        0,
        11,
        None,
        Some(single_group_manifest(&[1, 2, 3, 4, 5, 6, 7, 8], 16)),
    );
    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));

    // Replacing `cache-a` with `cache-b` must succeed immediately (deferred work holds no gate).
    let replaced_at = Instant::now();
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        session,
        "cache-b",
        dst_b_base,
        d_b_wire.as_bytes(),
        1,
        0,
        8,
    ));
    peer.flush_registrations();

    let mut saw_failed = false;
    let mut saw_reg_ack = false;
    while !(saw_failed && saw_reg_ack) {
        let frames = received.recv_timeout(Duration::from_millis(250)).unwrap();
        if let Ok((id, cache, rank)) = wire::registration_ack(&frames) {
            assert_eq!((id, cache.as_str(), rank), (8, "cache-b", 0));
            saw_reg_ack = true;
        } else {
            let msg = StatusMessage::from_frames(&frames).unwrap();
            assert_eq!((msg.room, msg.status), (0, TransferPoll::Failed));
            saw_failed = true;
        }
    }
    assert!(replaced_at.elapsed() < Duration::from_millis(250));
    assert!(peer.state().pending_chunks.is_empty());
    assert!(dest_a.iter().all(|&b| b == 0));

    // New room 1 (slot 0) transfers cleanly to `cache-b`.
    preallocate_history(&peer, "cache-b", 1, &[1, 2, 3, 4, 5, 6, 7, 8], 16);
    outbox.send(
        "r1",
        1,
        22,
        None,
        Some(single_group_manifest(&[1, 2, 3, 4, 5, 6, 7, 8], 16)),
    );
    assert_eq!(status(&received), (1, TransferPoll::Success));
    assert!(dest_b[8 * PACED_PAGE_BYTES..9 * PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x7E));

    drop(outbox);
    worker.join().unwrap();
}

#[test]
fn outbox_drop_drains_deferred_transfer_and_exits_worker() {
    let native = NativeLibrary::new();
    let mut source = vec![0u8; 5 * PACED_PAGE_BYTES];
    source[PACED_PAGE_BYTES..2 * PACED_PAGE_BYTES].fill(0x3C);
    let dest = vec![0u8; 5 * PACED_PAGE_BYTES];
    let src_base = source.as_ptr() as u64;
    let dst_base = dest.as_ptr() as u64;

    let p_local = paced_sharded_contract(Some(src_base), 4, 5);
    let p_wire = paced_sharded_contract(None, 4, 5);
    let d_wire = paced_sharded_contract(Some(dst_base), 1, 5);
    let incast = IncastConfig {
        pace_gbytes_per_sec: 100.0,
        min_stagger_us: 20_000, // slot 3 -> 60ms
    };
    let (peer, outbox, queue, worker) =
        start_paced_worker(&native, &p_local, &p_wire, src_base, 4, 3, incast);

    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(dest.as_ptr() as usize, dest.len())
        .unwrap();
    let (decode, received) = decode_socket();
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        receiver.session_id(),
        "cache-a",
        dst_base,
        d_wire.as_bytes(),
        1,
        0,
        7,
    ));
    let _ = received.recv_timeout(Duration::from_secs(2)).unwrap();

    preallocate_history(&peer, "cache-a", 0, &[1, 2, 3, 4], 8);
    outbox.send(
        "r0",
        0,
        11,
        None,
        Some(single_group_manifest(&[1, 2, 3, 4], 8)),
    );
    assert!(wait_until(Duration::from_secs(1), || queue.delayed_len() == 1));

    // Dropping `outbox` closes the queue; the worker drains the delayed item and exits cleanly.
    drop(outbox);
    worker.join().unwrap();
    assert_eq!(status(&received), (0, TransferPoll::Success));
    assert!(dest[4 * PACED_PAGE_BYTES..5 * PACED_PAGE_BYTES]
        .iter()
        .all(|&b| b == 0x3C));
    assert!(peer.state().pending_chunks.is_empty());
}

#[test]
fn unpaced_worker_holds_pending_chunk_until_write_completes() {
    let native = NativeLibrary::new();
    let mut source = vec![0u8; 2 * PACED_PAGE_BYTES];
    source[PACED_PAGE_BYTES..2 * PACED_PAGE_BYTES].fill(0x6B);
    let dest = vec![0u8; 2 * PACED_PAGE_BYTES];
    let src_base = source.as_ptr() as u64;
    let dst_base = dest.as_ptr() as u64;

    let p_local = paced_sharded_contract(Some(src_base), 1, 2);
    let p_wire = paced_sharded_contract(None, 1, 2);
    let d_wire = paced_sharded_contract(Some(dst_base), 1, 2);
    let (incoming, _received) = mpsc::channel();
    let transport = Transport::start(
        &PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: vec![],
            engine_rank: 0,
            metrics: None,
        },
        incoming,
    )
    .unwrap();
    let peer = Arc::new(Shared {
        transport,
        layout: PrefillLayout {
            local: Contract::from_wire(p_local.as_bytes()).unwrap(),
            wire: Contract::from_wire(p_wire.as_bytes()).unwrap(),
            arena_base: src_base,
            tp_size: 1,
            tp_rank: 0,
            pp_rank: 0,
            fields_by_stage: vec![vec!["layer.0.kv".to_owned()]],
        },
        state: Mutex::new(State::default()),
        status_rank: 0,
        failed_session_ttl: Duration::from_secs(30),
        metrics: None,
        layerwise: None,
        deferred: false,
        interval_fields: vec![],
        metadata_ready: Condvar::new(),
        incast: IncastConfig::default(),
        transfer_queues: Vec::new(),
    });
    let (sender, receiver_q) = mpsc::channel();
    let worker = {
        let peer = peer.clone();
        thread::spawn(move || peer.run_worker(&receiver_q))
    };
    let outbox = PrefillOutbox {
        shared: peer.clone(),
        queues: Arc::new(WorkerQueues::Unpaced(vec![sender])),
        staged: Staged::default(),
        armed_steps: Arc::new(Mutex::new(0)),
    };

    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    receiver
        .register(dest.as_ptr() as usize, dest.len())
        .unwrap();
    let (decode, received) = decode_socket();
    peer.handle_registration(&wire::registration_frames(
        "127.0.0.1",
        decode.port(),
        receiver.session_id(),
        "cache-a",
        dst_base,
        d_wire.as_bytes(),
        1,
        0,
        7,
    ));
    let _ = received.recv_timeout(Duration::from_secs(2)).unwrap();

    preallocate_history(&peer, "cache-a", 42, &[1], 2);
    native.block_writes();
    outbox.send("r42", 42, 11, None, Some(single_group_manifest(&[1], 2)));
    assert!(native.wait_write_entered(Duration::from_secs(2)));

    // `PendingChunk` must stay alive while `write_copies` executes so a
    // cancellation cannot acknowledge and release Decode pages mid-RDMA.
    assert_eq!(peer.state().pending_chunks.get(&42), Some(&1));
    peer.handle_cancellation(&wire::cancellation_frames(42, "cache-a"));
    peer.flush_cancellations();
    assert!(peer
        .state()
        .cancellation_replies
        .contains_key(&(42, "cache-a".to_owned())));

    native.release_writes();
    drop(outbox);
    worker.join().unwrap();
    assert!(peer.state().pending_chunks.is_empty());
    peer.flush_cancellations();
    assert!(!peer
        .state()
        .cancellation_replies
        .contains_key(&(42, "cache-a".to_owned())));
}
