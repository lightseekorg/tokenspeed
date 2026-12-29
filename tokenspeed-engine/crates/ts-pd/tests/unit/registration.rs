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

mod prometheus_test {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/prometheus.rs"
    ));
}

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
        metrics: None,
        layerwise: None,
        deferred: false,
        interval_fields: vec![],
        metadata_ready: Condvar::new(),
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
fn local_sender_replacement_errors_leave_the_decode_route_available() {
    let native = NativeLibrary::new();
    let mut peer = shared(&native);
    let session = "127.0.0.1:41001";
    register(&peer, "old", session, 42001);
    preallocate(&peer, "old", 7).unwrap();
    let old = peer.state().registrations["old"].clone();
    peer.write_copies(7, &old, &[]).unwrap();
    register(&peer, "new", session, 42002);
    preallocate(&peer, "new", 8).unwrap();
    let new = peer.state().registrations["new"].clone();
    let destinations = peer.state().destinations[&8].clone();

    let mut engines = Vec::new();
    while let Ok(engine) =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "local", "rdma", "")
    {
        engines.push(engine);
    }
    assert!(peer
        .write_copies(8, &new, &[])
        .unwrap_err()
        .contains("did not start"));
    assert!(peer.live_registrations(&destinations).is_ok());
    drop(engines);

    // The fixture supports eight regions per engine. A local failure to
    // register the replacement sender's source must also leave D available.
    Arc::get_mut(&mut peer.transport).unwrap().regions =
        (0..9).map(|i| (0x1000 + i * 8, 8)).collect();
    assert!(peer
        .write_copies(8, &new, &[])
        .unwrap_err()
        .contains("registering"));
    assert!(peer.live_registrations(&destinations).is_ok());
    Arc::get_mut(&mut peer.transport).unwrap().regions.clear();
    peer.write_copies(8, &new, &[]).unwrap();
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
    allocation_peer(native, bootstrap_timeout, true)
}

/// [`deferred_allocation_peer`] under the decode allocation policy
/// `deferred` selects.
fn allocation_peer(
    native: &NativeLibrary,
    bootstrap_timeout: Duration,
    deferred: bool,
) -> (PrefillPeer, PrefillOutbox, Mesh, Group) {
    let mut shared = shared(native);
    shared.deferred = deferred;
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
    let queues = Arc::new(Vec::new());
    let outbox = PrefillOutbox {
        shared: shared.clone(),
        queues: queues.clone(),
        armed_steps: Arc::new(Mutex::new(0)),
    };
    (
        PrefillPeer {
            shared,
            queues,
            stop: Arc::new(AtomicBool::new(false)),
            bootstrap_timeout,
            order: Vec::new(),
            senders: HashMap::new(),
            active_rooms: HashMap::new(),
            stall_logged_at: None,
            drain_logged_at: None,
            timeout_logged: false,
            progress_reported_at: None,
        },
        outbox,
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

/// The next message other than a registration acknowledgment or a progress
/// report that a Decode rank's socket receives within `timeout`.
fn next_status(received: &mpsc::Receiver<Vec<Bytes>>, timeout: Duration) -> Option<Vec<Bytes>> {
    let deadline = Instant::now() + timeout;
    loop {
        let frames = received
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .ok()?;
        if !wire::is_registration_ack(&frames) && !wire::is_prefill_progress(&frames) {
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
    let file = prometheus_test::unique_process_file(native.path().parent().unwrap(), "counter");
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

/// Poll `peer` for `span`, every few milliseconds, running `beat` before
/// each poll; returns every event seen.
fn poll_prefill_for(
    peer: &mut PrefillPeer,
    mesh: &mut Mesh,
    group: &Group,
    span: Duration,
    mut beat: impl FnMut(&PrefillPeer),
) -> Vec<PdEvent> {
    let deadline = Instant::now() + span;
    let mut events = Vec::new();
    while Instant::now() < deadline {
        beat(peer);
        events.extend(peer.poll(mesh, group).unwrap());
        thread::sleep(Duration::from_millis(5));
    }
    events
}

/// A Decode rank's waiting reports on `room`, at most every 100 ms.
fn waiting_beat(cache: &'static str, room: u64) -> impl FnMut(&PrefillPeer) {
    let mut sent: Option<Instant> = None;
    move |peer| {
        if sent.is_none_or(|at| at.elapsed() >= Duration::from_millis(100)) {
            sent = Some(Instant::now());
            peer.shared
                .handle(&wire::decode_waiting_frames(cache, &[room]));
        }
    }
}

#[test]
fn decode_waiting_reports_keep_a_request_bootstrapping_past_the_timeout_under_either_policy() {
    for deferred in [false, true] {
        let native = NativeLibrary::new();
        let (mut peer, outbox, mut mesh, group) =
            allocation_peer(&native, Duration::from_millis(300), deferred);
        let (decode, received) = decode_socket();
        register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
        peer.register("r", &room(7)).unwrap();
        if deferred {
            peer.shared.handle(&wire::announce_frames(7, "cache-a"));
            outbox.mark_pages_held(&["r".to_owned()]);
            assert_eq!(status(&received), (7, TransferPoll::Bootstrapped));
        }
        // The Decode node's admission queue is long: no destination for
        // five timeouts, but a waiting report every 100 ms.
        let events = poll_prefill_for(
            &mut peer,
            &mut mesh,
            &group,
            Duration::from_millis(1500),
            waiting_beat("cache-a", 7),
        );
        assert_eq!(events, [], "deferred={deferred}");
        // The reports stop: the request fails one timeout after the last,
        // and a later report of the room is answered with its failure.
        let silent = Instant::now();
        let events = poll_prefill_for(
            &mut peer,
            &mut mesh,
            &group,
            Duration::from_millis(600),
            |_| {},
        );
        assert_eq!(
            events,
            [
                PdEvent::Failed("r".to_owned()),
                PdEvent::Stopped("r".to_owned())
            ],
            "deferred={deferred}"
        );
        assert!(silent.elapsed() >= Duration::from_millis(250));
        while received.try_recv().is_ok() {}
        peer.shared
            .handle(&wire::decode_waiting_frames("cache-a", &[7]));
        assert_eq!(status(&received), (7, TransferPoll::Failed));
    }
}

#[test]
fn a_decode_waiting_report_restarts_an_unclaimed_rooms_clock_and_creates_no_room() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, _received) = decode_socket();
    register(&peer, "cache-a", "127.0.0.1:41001", decode.port());
    peer.handle(&wire::decode_waiting_frames("cache-a", &[5]));
    assert!(peer.state().unclaimed.is_empty());
    peer.state().touch(6);
    let touched = peer.state().unclaimed[&6];
    thread::sleep(Duration::from_millis(20));
    peer.handle(&wire::decode_waiting_frames("cache-a", &[6]));
    assert!(peer.state().unclaimed[&6] > touched);
}

/// The rooms of the prefill progress reports in `frames`.
fn progress_reports(frames: impl IntoIterator<Item = Vec<Bytes>>) -> Vec<(i64, Vec<u64>)> {
    frames
        .into_iter()
        .filter(|frames| wire::is_prefill_progress(frames))
        .map(|frames| wire::prefill_progress(&frames).unwrap())
        .collect()
}

#[test]
fn a_request_reports_progress_to_its_destination_until_it_holds_its_pages() {
    let native = NativeLibrary::new();
    let (mut peer, outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let (decode, received) = decode_socket();
    register(&peer.shared, "cache-a", "127.0.0.1:41001", decode.port());
    peer.register("r", &room(7)).unwrap();
    peer.shared.handle(&wire::announce_frames(7, "cache-a"));
    // Queued or computing: its announcer hears about once a second.
    poll_prefill_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(2300),
        |_| {},
    );
    let reports = progress_reports(received.try_iter());
    assert!(reports.len() >= 2, "{reports:?}");
    assert!(reports.iter().all(|report| *report == (0, vec![7])));
    // Holding its pages it waits for its destination: no more reports.
    outbox.mark_pages_held(&["r".to_owned()]);
    thread::sleep(Duration::from_millis(100));
    while received.try_recv().is_ok() {}
    poll_prefill_for(
        &mut peer,
        &mut mesh,
        &group,
        Duration::from_millis(1300),
        |_| {},
    );
    assert_eq!(progress_reports(received.try_iter()), []);
}

#[test]
fn a_room_writes_every_destination_at_once() {
    let native = NativeLibrary::new();
    let peer = Arc::new(shared(&native));
    let source = Arc::new(vec![73u8; 32]);
    peer.transport
        .engine()
        .register(source.as_ptr() as usize, source.len())
        .unwrap();
    // Two decode ranks of one room, as a TP1 prefill rank writes a TP2
    // decode node: the same blocks to each.
    let mut destinations = Vec::new();
    let mut receivers = Vec::new();
    for (cache, port) in [("cache-a", 42001), ("cache-b", 42002)] {
        let destination = Arc::new(vec![0u8; 32]);
        let receiver =
            ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
                .unwrap();
        receiver
            .register(destination.as_ptr() as usize, destination.len())
            .unwrap();
        let session = receiver.session_id();
        register(&peer, cache, session, port);
        let registration = peer
            .plan_registration(&registration(cache, session, port))
            .unwrap();
        let copies = vec![Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: vec![destination.as_ptr() as u64],
            lengths: vec![32],
        }];
        destinations.push(destination);
        receivers.push((receiver, (registration, copies)));
    }
    // The room is live: its first destination pre-allocated.
    preallocate(&peer, "cache-a", 1).unwrap();
    let prepared: Vec<_> = receivers
        .iter()
        .map(|(_, prepared)| prepared.clone())
        .collect();
    // The first write does not return: the second is under way meanwhile.
    native.block_writes();
    let writer = {
        let peer = peer.clone();
        thread::spawn(move || peer.write_destinations(1, &prepared))
    };
    assert!(native.wait_writes_entered(2, Duration::from_secs(2)));
    native.release_writes();
    writer.join().unwrap().unwrap();
    for destination in &destinations {
        assert_eq!(**destination, *source);
    }
}
