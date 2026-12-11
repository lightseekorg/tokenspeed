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
use crate::tests_support::{captured, transfer_sample, NativeLibrary};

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
    shared_with_regions(native, Vec::new())
}

fn shared_with_regions(native: &NativeLibrary, regions: Vec<(usize, usize)>) -> Shared {
    shared_with(native, regions, Duration::from_secs(60), None)
}

fn shared_with(
    native: &NativeLibrary,
    regions: Vec<(usize, usize)>,
    write_timeout: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
) -> Shared {
    let (incoming, _received) = mpsc::channel();
    let transport = Transport::start(
        &PeerConfig {
            library: native.path().to_path_buf(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions,
            engine_rank: 0,
            metrics: metrics.clone(),
        },
        incoming,
    )
    .unwrap();
    Shared {
        panic_write: AtomicBool::new(false),
        panic_plan: AtomicBool::new(false),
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
        engine_rank_label: "0".to_owned(),
        failed_session_ttl: Duration::from_secs(30),
        write_watch: crate::watchdog::WriteWatch::default(),
        write_timeout,
        metrics,
        layerwise: None,
        deferred: false,
        interval_fields: vec![],
        metadata_ready: Condvar::new(),
        unsafe_retirement_timeout: None,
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

/// The next cancellation acknowledgment, skipping registration replies.
fn cancellation_ack(replies: &mpsc::Receiver<Vec<Bytes>>) -> Option<(u64, String, i64)> {
    loop {
        let frames = replies.recv_timeout(Duration::from_secs(5)).ok()?;
        if let Ok(ack) = wire::cancellation_ack(&frames) {
            return Some(ack);
        }
    }
}

#[test]
fn a_write_that_never_reached_the_transport_never_withholds_the_acknowledgment() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, replies) = decode_socket();
    let session = "127.0.0.1:41001";
    register(&peer, "cache-a", session, decode.port());
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    let old = peer
        .plan_registration(&registration("cache-a", session, decode.port()))
        .unwrap();
    peer.write_copies(1, &old, &[]).unwrap();
    // A new cache incarnation under the same session addresses a fresh
    // engine, which cannot start.
    peer.state().clear(1);
    register(&peer, "cache-b", session, decode.port());
    assert_eq!(preallocate(&peer, "cache-b", 2), Ok(()));
    let fresh = peer
        .plan_registration(&registration("cache-b", session, decode.port()))
        .unwrap();
    native.fail_creates();
    let refused = peer.write_copies(2, &fresh, &[]).unwrap_err();
    assert!(refused.contains("Mooncake transfer failed"), "{refused}");
    // The failed call never reached the fabric, so the room owes the Decode
    // rank no fence: its cancellation is acknowledged instead of pinning the
    // pages until this rank restarts.
    peer.handle_cancellation(&wire::cancellation_frames(2, "cache-b"));
    let ack = cancellation_ack(&replies).expect("a cancellation acknowledgment");
    assert_eq!(ack, (2, "cache-b".to_owned(), 0));
}

#[test]
fn a_write_that_returned_an_error_still_withholds_the_acknowledgment() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    let (decode, replies) = decode_socket();
    let session = "127.0.0.1:41001";
    register(&peer, "cache-a", session, decode.port());
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    let planned = peer
        .plan_registration(&registration("cache-a", session, decode.port()))
        .unwrap();
    // No engine answers that session, so the native call returns an error;
    // whether it was submitted first is unknowable, so the room stays fenced
    // until this rank restarts.
    let refused = peer
        .write_copies(
            1,
            &planned,
            &[Copy::Spans {
                sources: vec![0x1000],
                destinations: vec![0x2000],
                lengths: vec![16],
            }],
        )
        .unwrap_err();
    assert!(refused.contains("Mooncake transfer failed"), "{refused}");
    peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
    // Registration replies may arrive; no cancellation acknowledgment may.
    while let Ok(frames) = replies.recv_timeout(Duration::from_millis(300)) {
        assert!(
            wire::cancellation_ack(&frames).is_err(),
            "a room whose write may have landed must not acknowledge"
        );
    }
}

#[test]
fn an_unroutable_cancellation_is_reported_once_per_stall_interval() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    // The Decode rank retransmits a cancellation every second; the reason is
    // named once, not once per retransmission.
    let log = captured(|| {
        peer.handle_cancellation(&wire::cancellation_frames(9, "unknown-cache"));
        peer.handle_cancellation(&wire::cancellation_frames(9, "unknown-cache"));
        // A room this rank does not track shares the one throttle entry, so
        // the map stays bounded by the tracked rooms.
        peer.handle_cancellation(&wire::cancellation_frames(10, "unknown-cache"));
    });
    assert_eq!(
        log.matches("ts_prefill_cancellation_unroutable").count(),
        1,
        "{log}"
    );
}

#[test]
fn a_withheld_acknowledgment_is_reported_once_per_reason() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    register(&peer, "cache-a", "127.0.0.1:41001", 42001);
    assert_eq!(preallocate(&peer, "cache-a", 1), Ok(()));
    peer.state().pending_chunks.insert(1, 1);
    let queued = captured(|| {
        peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
        peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
    });
    assert_eq!(
        queued.matches("ts_prefill_cancellation_withheld").count(),
        1,
        "{queued}"
    );
    assert!(queued.contains("queued or executing"), "{queued}");
    // A different reason reports again; the same one stays throttled.
    peer.state().uncertain.insert(1, Instant::now());
    let landed = captured(|| {
        peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
        peer.handle_cancellation(&wire::cancellation_frames(1, "cache-a"));
    });
    assert_eq!(
        landed.matches("ts_prefill_cancellation_withheld").count(),
        1,
        "{landed}"
    );
    assert!(landed.contains("failed and may still land"), "{landed}");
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
            write_stall_logged_at: None,
            timeout_logged: false,
            observed_at: None,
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

#[test]
fn a_write_waiting_for_its_cache_sender_is_not_in_flight() {
    let native = NativeLibrary::new();
    let peer = Arc::new(shared(&native));
    let source = Arc::new(vec![41u8; 32]);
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
    replies.recv_timeout(Duration::from_secs(5)).unwrap();
    preallocate(&peer, "cache-a", 1).unwrap();
    let installed = peer.plan_registration(&frames).unwrap();
    let (reached, reached_at) = mpsc::channel();
    // A replacement registers every region while holding the sender; this
    // test holds it instead, as a slow replacement would.
    let sender = peer
        .transport
        .cache_sender
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let writer = {
        let peer = peer.clone();
        let source = source.clone();
        let destination = destination.clone();
        thread::spawn(move || {
            reached.send(()).unwrap();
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
    reached_at.recv_timeout(Duration::from_secs(5)).unwrap();
    // Let the writer reach the sender it cannot take.
    thread::sleep(Duration::from_millis(200));
    // Queueing for the sender is not this worker's native work: the room is
    // neither in flight nor past its budget, however slow the replacement.
    assert_eq!(peer.write_watch.in_flight(), 0);
    assert_eq!(
        peer.stalled_writes(Instant::now() + peer.write_timeout)
            .count,
        0
    );
    drop(sender);
    writer.join().unwrap().unwrap();
    assert_eq!(*destination, *source);
}

#[test]
fn a_write_creating_its_fresh_engine_is_in_flight() {
    let native = NativeLibrary::new();
    let source = Arc::new(vec![41u8; 32]);
    let destination = Arc::new(vec![0u8; 32]);
    // A fresh engine registers the sender's regions, so the write can copy
    // from one of them.
    let peer = Arc::new(shared_with_regions(
        &native,
        vec![(source.as_ptr() as usize, source.len())],
    ));
    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    receiver
        .register(destination.as_ptr() as usize, destination.len())
        .unwrap();
    let session = receiver.session_id();
    let (decode, replies) = decode_socket();
    let frames = registration("cache-a", session, decode.port());
    peer.handle_registration(&frames);
    replies.recv_timeout(Duration::from_secs(5)).unwrap();
    preallocate(&peer, "cache-a", 1).unwrap();
    let installed = peer.plan_registration(&frames).unwrap();
    // The sender last addressed this endpoint under another cache, so this
    // write has to replace its engine for the session.
    peer.transport
        .cache_sender
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .sessions
        .insert(session.to_owned(), "cache-old".to_owned());
    native.block_creates();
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
    assert!(native.wait_create_entered(Duration::from_secs(5)));
    // Creating the fresh engine is native work the worker runs: it is in
    // flight and, past the budget, stalled.
    assert_eq!(peer.write_watch.in_flight(), 1);
    assert_eq!(
        peer.stalled_writes(Instant::now() + peer.write_timeout)
            .count,
        1
    );
    native.release_creates();
    writer.join().unwrap().unwrap();
    assert_eq!(*destination, *source);
}

/// A peer with two registered regions whose sender last addressed the cache
/// under another name, so its next write replaces the engine. Returns the
/// receiver engine (it must outlive the write), the installed registration,
/// and the buffers the write copies between.
struct ReplacingWrite {
    peer: Arc<Shared>,
    receiver: ts_mooncake::Engine,
    installed: Registration,
    source: Arc<Vec<u8>>,
    /// A second registered region. The transport keeps its address, so it
    /// must outlive every engine that registers it.
    other: Arc<Vec<u8>>,
    destination: Arc<Vec<u8>>,
}

fn replacing_engine_setup(
    native: &NativeLibrary,
    write_timeout: Duration,
    metrics: Option<Arc<ts_metrics::KvTransferMetrics>>,
) -> ReplacingWrite {
    let source = Arc::new(vec![41u8; 32]);
    let other = Arc::new(vec![7u8; 32]);
    let destination = Arc::new(vec![0u8; 32]);
    let peer = Arc::new(shared_with(
        native,
        vec![
            (source.as_ptr() as usize, source.len()),
            (other.as_ptr() as usize, other.len()),
        ],
        write_timeout,
        metrics,
    ));
    let receiver =
        ts_mooncake::Engine::start(peer.transport.library.clone(), "127.0.0.1", "rdma", "")
            .unwrap();
    receiver
        .register(destination.as_ptr() as usize, destination.len())
        .unwrap();
    let session = receiver.session_id();
    let (decode, replies) = decode_socket();
    let frames = registration("cache-a", session, decode.port());
    peer.handle_registration(&frames);
    replies.recv_timeout(Duration::from_secs(5)).unwrap();
    preallocate(&peer, "cache-a", 1).unwrap();
    let installed = peer.plan_registration(&frames).unwrap();
    peer.transport
        .cache_sender
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .sessions
        .insert(session.to_owned(), "cache-old".to_owned());
    ReplacingWrite {
        peer,
        receiver,
        installed,
        source,
        other,
        destination,
    }
}

fn spawn_write(
    peer: &Arc<Shared>,
    installed: Registration,
    source: Arc<Vec<u8>>,
    destination: Arc<Vec<u8>>,
) -> thread::JoinHandle<Result<(), String>> {
    let peer = peer.clone();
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
}

#[test]
fn a_write_that_cannot_start_does_not_fail_the_decodes_session() {
    let native = NativeLibrary::new();
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed,
        source,
        other: _other,
        destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), None);
    let cache = installed.cache_id.clone();
    // The fresh engine cannot register, so the call never reached the remote.
    native.fail_registers();
    assert!(peer
        .write_copies(
            1,
            &installed,
            &[Copy::Spans {
                sources: vec![source.as_ptr() as u64],
                destinations: vec![destination.as_ptr() as u64],
                lengths: vec![32],
            }],
        )
        .is_err());
    // A local engine failure says nothing about the Decode cache's session.
    assert!(!peer.state().failed_sessions.contains_key(&cache));
}

#[test]
fn the_latency_sample_excludes_engine_addressing() {
    let native = NativeLibrary::new();
    let directory =
        std::env::temp_dir().join(format!("ts-pd-latency-boundary-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed,
        source,
        other: _other,
        destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), Some(metrics));
    native.block_creates();
    let writer = spawn_write(&peer, installed, source.clone(), destination.clone());
    assert!(native.wait_create_entered(Duration::from_secs(5)));
    // Addressing the engine is not the send: no sample yet.
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_latency_seconds_count"),
        0.0
    );
    native.release_creates();
    writer.join().unwrap().unwrap();
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_latency_seconds_count"),
        1.0
    );
    assert_eq!(*destination, *source);
}

#[test]
fn a_write_keeps_the_watchdog_over_the_engine_destroy() {
    let native = NativeLibrary::new();
    let directory =
        std::env::temp_dir().join(format!("ts-pd-destroy-watch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed,
        source,
        other: _other,
        destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), Some(metrics));
    let session = installed.session_id.clone();
    native.block_writes();
    let _destroys = native.block_destroys();
    let writer = spawn_write(&peer, installed, source.clone(), destination.clone());
    assert!(native.wait_write_entered(Duration::from_secs(5)));
    // Address the same session under a third cache while the write is still
    // in the barrier, so the write holds the replaced engine's last
    // reference and its destroy runs on the write's path.
    peer.transport
        .cache_engine(&session, "cache-b", &mut || {})
        .unwrap();
    native.release_writes();
    assert!(native.wait_destroy_entered(Duration::from_secs(5)));
    // The destroy runs before the write returns, still under its record, and
    // the sent chunk's metrics were recorded before it.
    assert_eq!(peer.write_watch.in_flight(), 1);
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_latency_seconds_count"),
        1.0
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_size_bytes_total"),
        32.0
    );
    native.release_destroys();
    writer.join().unwrap().unwrap();
    assert_eq!(*destination, *source);
}

#[test]
fn a_write_that_unwinds_withholds_its_room_and_fails_the_session() {
    let native = NativeLibrary::new();
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed,
        source,
        other: _other,
        destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), None);
    let cache = installed.cache_id.clone();
    peer.panic_next_write();
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        peer.write_copies(
            1,
            &installed,
            &[Copy::Spans {
                sources: vec![source.as_ptr() as u64],
                destinations: vec![destination.as_ptr() as u64],
                lengths: vec![32],
            }],
        )
    }));
    // The write path unwound after a native call was issued, so the write may
    // have landed: the room's cancellation stays withheld and its session is
    // suspect.
    assert!(unwound.is_err());
    // The record stays: a native call may not have returned, so the rank
    // keeps reporting the write instead of looking healthy.
    assert_eq!(peer.write_watch.in_flight(), 1);
    let state = peer.state();
    assert!(state.uncertain.contains_key(&1));
    assert!(state.unwound.contains(&1));
    assert!(state.failed_sessions.contains_key(&cache));
}

#[test]
fn a_poisoned_state_lock_still_fails_the_unwound_room() {
    let native = NativeLibrary::new();
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed: _installed,
        source: _source,
        other: _other,
        destination: _destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), None);
    peer.state_after_unwind()
        .rooms
        .update(1, TransferPoll::Bootstrapped);
    // A panic while the state lock is held poisons it.
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _state = peer.state.lock().expect("fresh state lock");
        panic!("test: a panic under the state lock");
    }));
    assert!(unwound.is_err());
    assert!(peer.state.is_poisoned());
    // Recovery must not panic again: the room still fails and withholds its
    // acknowledgment.
    peer.fail_room_after_write_unwind(1);
    let state = peer.state_after_unwind();
    assert!(state.uncertain.contains_key(&1));
    assert!(state.unwound.contains(&1));
    assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
}

/// A worker that unwound before issuing any write fails its room, and its
/// cancellation may be acknowledged instead of being withheld until restart.
#[test]
fn an_unwind_outside_the_write_path_fails_its_room_without_withholding_it() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    {
        let mut state = peer.state();
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Bootstrapping);
    }
    assert!(!peer.record_worker_unwind(1));
    let state = peer.state();
    assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
    assert!(!state.uncertain.contains_key(&1));
    assert!(!state.unwound.contains(&1));
    assert!(state.writes_retired(1));
    assert!(state.cancellation_ready(1));
}

/// A transfer worker that unwinds before issuing a write fails its room
/// through the catch-all, and the room's pages may retire.
#[test]
fn a_worker_unwound_before_its_write_fails_its_room() {
    let native = NativeLibrary::new();
    let (peer, _outbox, _mesh, _group) = deferred_allocation_peer(&native, Duration::from_secs(60));
    {
        let mut state = peer.shared.state();
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Bootstrapping);
    }
    peer.shared.panic_next_plan();
    let (queue, chunks) = mpsc::channel();
    queue
        .send(QueuedChunk {
            chunk: Chunk::Full {
                room: 1,
                source: None,
                bootstrap_token: -1,
                spec_candidate_ids: None,
            },
            _retirement: PendingChunk {
                shared: peer.shared.clone(),
                room: 1,
            },
        })
        .unwrap();
    drop(queue);
    peer.shared.run_worker(&chunks);
    let state = peer.shared.state();
    assert_eq!(state.rooms.get(1), Some(TransferPoll::Failed));
    assert!(!state.uncertain.contains_key(&1));
    assert!(!state.unwound.contains(&1));
    assert!(state.cancellation_ready(1));
}

/// The write path's own catch owns an unwound write: the worker's catch-all
/// neither fails the room a second time nor releases it.
#[test]
fn a_write_path_unwind_is_left_to_the_write_catch() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    {
        let mut state = peer.state();
        state.tracked.insert(1);
        state.rooms.update(1, TransferPoll::Bootstrapping);
        state.uncertain.insert(1, Instant::now());
        state.unwound.insert(1);
    }
    assert!(!peer.record_worker_unwind(1));
    let state = peer.state();
    assert_eq!(state.rooms.get(1), Some(TransferPoll::Bootstrapping));
    assert!(state.uncertain.contains_key(&1));
    assert!(!state.cancellation_ready(1));
}

/// A poisoned state lock still lets the worker fail a room that issued no
/// write, and tells the worker to stop.
#[test]
fn an_unwind_outside_the_write_path_fails_its_room_under_a_poisoned_lock() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    {
        let mut state = peer.state();
        state.tracked.insert(2);
        state.rooms.update(2, TransferPoll::Bootstrapping);
    }
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _state = peer.state.lock().expect("fresh state lock");
        panic!("test: a panic under the state lock");
    }));
    assert!(poisoned.is_err());
    assert!(peer.record_worker_unwind(2));
    let state = peer.state_after_unwind();
    assert_eq!(state.rooms.get(2), Some(TransferPoll::Failed));
    assert!(!state.uncertain.contains_key(&2));
}

/// A write that may have landed is recorded even though bookkeeping after it
/// can panic on a poisoned lock, so the room keeps withholding its
/// cancellation instead of being classified as write-free.
#[test]
fn a_write_that_may_have_landed_is_recorded_before_a_poisoned_lock_panics() {
    let native = NativeLibrary::new();
    let peer = shared(&native);
    {
        let mut state = peer.state();
        state.tracked.insert(3);
        state.rooms.update(3, TransferPoll::Bootstrapping);
    }
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _state = peer.state.lock().expect("fresh state lock");
        panic!("test: a panic under the state lock");
    }));
    assert!(poisoned.is_err());
    peer.mark_write_may_have_landed(3, "cache");
    let state = peer.state_after_unwind();
    assert!(state.uncertain.contains_key(&3));
    assert!(!state.cancellation_ready(3));
}

/// A room whose write may still be in flight never retires, so it stays
/// tracked for the process lifetime and its id cannot be registered for a
/// new request: reuse is refused as already active before the tombstone
/// could ever be reached.
#[test]
fn an_unwound_room_stays_tracked_and_never_stops() {
    let native = NativeLibrary::new();
    let (mut peer, _outbox, mut mesh, group) =
        deferred_allocation_peer(&native, Duration::from_secs(60));
    let bootstrap = room(7);
    peer.register("r", &bootstrap).unwrap();
    {
        let mut state = peer.shared.state();
        state.uncertain.insert(7, Instant::now());
        state.unwound.insert(7);
        state.rooms.record_failure(7, "the worker unwound");
        state.rooms.update(7, TransferPoll::Failed);
    }
    let events = peer.poll(&mut mesh, &group).unwrap();
    assert!(
        events.contains(&PdEvent::Failed("r".to_owned())),
        "{events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, PdEvent::Stopped(_))),
        "an unwound room must never retire its pages: {events:?}"
    );
    // The room is still active, so its id cannot be registered again.
    let error = peer.register("again", &bootstrap).unwrap_err().to_string();
    assert!(error.contains("already active"), "{error}");
}

#[test]
fn a_failed_send_marks_its_room_before_the_engine_release() {
    let native = NativeLibrary::new();
    let ReplacingWrite {
        peer,
        receiver: _receiver,
        installed,
        source,
        other: _other,
        destination,
    } = replacing_engine_setup(&native, Duration::from_secs(60), None);
    let session = installed.session_id.clone();
    let cache = installed.cache_id.clone();
    native.block_writes();
    native.fail_writes_to(&session);
    let _destroys = native.block_destroys();
    let writer = spawn_write(&peer, installed, source, destination);
    assert!(native.wait_write_entered(Duration::from_secs(5)));
    // The write holds the replaced engine; addressing the session under a
    // third cache makes its release destroy that engine.
    peer.transport
        .cache_engine(&session, "cache-b", &mut || {})
        .unwrap();
    native.release_writes();
    assert!(native.wait_destroy_entered(Duration::from_secs(5)));
    // The failure was recorded before the blocked release.
    {
        let state = peer.state();
        assert!(state.uncertain.contains_key(&1));
        assert!(state.failed_sessions.contains_key(&cache));
    }
    native.release_destroys();
    assert!(writer.join().unwrap().is_err());
}
