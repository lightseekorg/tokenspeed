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

//! Safe cancellation through the real peers, sockets and bootstrap service.

use bytes::Bytes;
use std::{
    sync::atomic::{AtomicI64, Ordering},
    thread,
    time::{Duration, Instant},
};
use ts_pd::{BootstrapInfo, PdEvent, TransferPeer};

#[path = "../src/tests_support.rs"]
mod native;
mod support;
use native::{transfer_labeled_samples, transfer_sample, transfer_samples};
use support::*;

fn prepare(
    pair: &mut Pair,
    rid: &str,
    mesh: &mut ts_collective::Mesh,
    group: &ts_collective::Group,
) {
    pair.prefill.register(rid, &pair.bootstrap).unwrap();
    pair.decode.register(rid, &pair.bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
}

/// [`prepare`] for a room other than the pair's bootstrap room.
fn prepare_room(
    pair: &mut Pair,
    rid: &str,
    room: u64,
    mesh: &mut ts_collective::Mesh,
    group: &ts_collective::Group,
) {
    let bootstrap = BootstrapInfo {
        room,
        ..pair.bootstrap.clone()
    };
    pair.prefill.register(rid, &bootstrap).unwrap();
    pair.decode.register(rid, &bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
}

#[test]
fn cancellation_before_connection_does_not_wait_for_a_prefill_request() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
    );
    let (mut mesh, group) = single_rank();
    pair.decode.register("cancelled", &pair.bootstrap).unwrap();
    pair.decode.cancel("cancelled");
    pair.decode.cancel("cancelled");
    pair.decode.cancel("unknown");
    expect_cancelled(&mut pair.decode, "cancelled", &mut mesh, &group);
    // A plan already handed to the forward thread cannot publish a late manifest.
    pair.admit("cancelled");
    assert!(!pair.decode.has_in_flight());
    pair.decode_outbox.release_registration().unwrap();
    assert!(destination.iter().all(|&byte| byte == 0));
}

#[test]
fn an_unclaimed_room_cancels_without_waiting_for_ttl_and_cannot_be_revived() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
    );
    let (mut mesh, group) = single_rank();
    let rid = "unclaimed";
    pair.decode.register(rid, &pair.bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    pair.decode.cancel(rid);
    pair.decode.cancel(rid);
    expect_cancelled(&mut pair.decode, rid, &mut mesh, &group);
    assert!(!pair.decode.has_in_flight());
    // A delayed manifest and claim cannot restart the cancelled room.
    let manifest = br#"{"groups":[{"group_id":"history","block_ids":[1,2,3]}],"prefix_len":0,"prompt_len":48,"state_prefix_cached":false}"#;
    push(
        pair.prefill.port(),
        vec![
            Bytes::from(pair.bootstrap.room.to_string()),
            Bytes::from(pair.decode.cache_id()),
            Bytes::from_static(manifest),
        ],
    );
    pair.prefill
        .register("late-claim", &pair.bootstrap)
        .unwrap();
    expect_cancelled(&mut pair.prefill, "late-claim", &mut mesh, &group);
    assert!(destination.iter().all(|&byte| byte == 0));
}

#[test]
fn cancellation_retires_queued_layerwise_work_before_releasing_the_room() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let steps = Box::new(AtomicI64::new(0));
    let mut pair = pair_with(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
        Some(steps.as_ptr() as usize),
    );
    let (mut mesh, group) = single_rank();
    let rid = "queued";
    prepare(&mut pair, rid, &mut mesh, &group);
    for _ in 0..64 {
        pair.prefill_outbox
            .arm_layerwise(&prompt_forward(rid))
            .unwrap();
    }
    pair.decode.cancel(rid);
    expect_cancelled(&mut pair.decode, rid, &mut mesh, &group);
    expect_cancelled(&mut pair.prefill, rid, &mut mesh, &group);
    steps.store(1000, Ordering::Release);
    thread::sleep(Duration::from_millis(100));
    assert!(
        destination.iter().all(|&byte| byte == 0),
        "cancelled queued work resumed writes"
    );
    assert!(!pair.decode.has_in_flight() && !pair.prefill.has_in_flight());
}

#[test]
fn cancellation_cannot_release_pages_while_a_native_write_is_executing() {
    blocked_write_retirement(true);
}

#[test]
fn a_prefill_failure_also_requires_remote_write_retirement_before_decode_releases() {
    blocked_write_retirement(false);
}

fn blocked_write_retirement(cancel_decode: bool) {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let mut destination = vec![0u8; BYTES];
    let mut pair = pair(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    if cancel_decode {
        pair.decode.cancel(rid);
        pair.decode.cancel(rid);
    }
    // Without a local abort, Decode must treat the ordinary failure report
    // as cancellation intent, not proof that its pages are free to reuse.
    pair.prefill.cancel(rid);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(5);
    let mut decode_events = Vec::new();
    let mut prefill_events = Vec::new();
    let expected_failure = [PdEvent::Failed(rid.to_owned())];
    loop {
        decode_events.extend(pair.decode.poll(&mut mesh, &group).unwrap());
        prefill_events.extend(pair.prefill.poll(&mut mesh, &group).unwrap());
        assert!(
            expected_failure.starts_with(&decode_events),
            "stopped before write retirement: {decode_events:?}"
        );
        assert!(
            expected_failure.starts_with(&prefill_events),
            "stopped before write retirement: {prefill_events:?}"
        );
        assert!(pair.decode.has_in_flight() && pair.prefill.has_in_flight());
        if decode_events == expected_failure
            && prefill_events == expected_failure
            && started.elapsed() >= Duration::from_millis(150)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "failure was not reported while the write was blocked"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(decode_events, expected_failure);
    assert_eq!(prefill_events, expected_failure);
    assert!(pair.decode_outbox.release_registration().is_err());
    assert!(pair.prefill_outbox.release_registration().is_err());
    library.release_writes();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Stopped(rid.to_owned())
    );
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Stopped(rid.to_owned())
    );
    assert!(!pair.decode.has_in_flight() && !pair.prefill.has_in_flight());
    destination.fill(0);
    thread::sleep(Duration::from_millis(100));
    assert!(
        destination.iter().all(|&byte| byte == 0),
        "a retired write touched recycled pages"
    );
    transfer_one(&mut pair, "next", 4243, &mut mesh, &group);
    assert!(landed(&destination, &source));
}

#[test]
fn a_cancellation_unacknowledged_past_the_receive_budget_is_retired_by_revoking_the_transport() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let mut destination = vec![0u8; BYTES];
    let budget = Duration::from_secs(3);
    let mut pair = pair_with_waiting_timeout(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
        budget,
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    // The write is executing, so Prefill withholds its acknowledgment, as
    // a dead Prefill rank would.
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    let failed = Instant::now();
    // Another request is connected, within its own budget, but not admitted
    // yet when the transport is replaced.
    thread::sleep(budget / 2);
    let queued = BootstrapInfo {
        room: 4343,
        ..pair.bootstrap.clone()
    };
    pair.decode.register("queued", &queued).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped("queued".to_owned())
    );
    let cache_id = pair.decode.cache_id();
    thread::sleep((failed + budget).saturating_duration_since(Instant::now()));
    // Past the budget, a poll starts replacing the transfer engine.
    assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
    let deadline = Instant::now() + Duration::from_secs(10);
    while pair.decode.cache_id() == cache_id {
        assert!(Instant::now() < deadline, "the transport was not replaced");
        thread::sleep(Duration::from_millis(1));
    }
    let fresh = pair.decode.cache_id();
    // The queued request failed with the replaced transport; admitting it
    // now must not publish a manifest no Prefill rank could acknowledge
    // (which would take another revocation to retire).
    pair.admit("queued");
    let expected = [
        PdEvent::Stopped(rid.to_owned()),
        PdEvent::Failed("queued".to_owned()),
        PdEvent::Stopped("queued".to_owned()),
    ];
    let mut events = Vec::new();
    while !expected.iter().all(|event| events.contains(event)) {
        events.extend(pair.decode.poll(&mut mesh, &group).unwrap());
        assert!(Instant::now() < deadline, "not retired: {events:?}");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(events.len(), expected.len(), "{events:?}");
    assert_eq!(
        pair.decode.cache_id(),
        fresh,
        "the transport was replaced again"
    );
    assert!(!pair.decode.has_in_flight());
    // A sleep and wake replace the engine again while the revoked write is
    // still blocked: its old session must not resolve to the new engine.
    pair.decode_outbox.release_registration().unwrap();
    pair.decode_outbox.restore_registration().unwrap();
    // The pages hold other data now; the writer, released, cannot reach them.
    destination.fill(0xa5);
    library.release_writes();
    expect_cancelled(&mut pair.prefill, rid, &mut mesh, &group);
    thread::sleep(Duration::from_millis(100));
    assert!(
        destination.iter().all(|&byte| byte == 0xa5),
        "a revoked write reached recycled pages"
    );
    // The same Prefill rank serves the next request through the fresh engine.
    destination.fill(0);
    transfer_one(&mut pair, "next", 4444, &mut mesh, &group);
    assert!(landed(&destination, &source));
}

#[test]
fn a_revocation_whose_deregistration_fails_keeps_waiting_for_acknowledgments() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let budget = Duration::from_secs(2);
    let mut pair = pair_with_waiting_timeout(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
        budget,
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    let cache_id = pair.decode.cache_id();
    library.fail_unregistrations();
    thread::sleep(budget);
    assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
    let deadline = Instant::now() + Duration::from_secs(10);
    while pair.decode.cache_id() == cache_id {
        assert!(Instant::now() < deadline, "the transport was not replaced");
        thread::sleep(Duration::from_millis(1));
    }
    // The replaced engine kept the cache registered, so its writer is not
    // fenced: the receive keeps waiting, and starts no other revocation.
    let fresh = pair.decode.cache_id();
    let waited = Instant::now() + 2 * budget;
    while Instant::now() < waited {
        assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(pair.decode.cache_id(), fresh);
    assert!(pair.decode.has_in_flight());
    // The write lands in still-pinned pages, then Prefill acknowledges.
    library.release_writes();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Stopped(rid.to_owned())
    );
    // The cache stays registered with the replaced engine: never released.
    let refused = pair.decode_outbox.release_registration().unwrap_err();
    assert!(refused.contains("kept it registered"), "{refused}");
}

#[test]
fn a_native_write_that_never_returns_is_reported() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let budget = Duration::from_secs(2);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-stalled-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "rdma",
        budget,
        Duration::from_secs(60),
        Duration::from_secs(120),
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    // Within its budget the write may still return: the rank keeps serving.
    assert!(pair.prefill.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_stalled_writes"),
        0.0
    );
    thread::sleep(budget);
    // Past it the worker is lost and the room can never retire: the rank
    // reports it and keeps serving, and a supervisor decides what happens to
    // the instance. The frozen-round entry reports it without a poll.
    pair.prefill.observe();
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_stalled_writes"),
        1.0
    );
    assert!(pair.prefill.poll(&mut mesh, &group).unwrap().is_empty());
    // The stall is reported, not enforced: no event stops the room.
    library.release_writes();
}

#[test]
fn a_write_watchdog_of_zero_never_reports() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let directory =
        std::env::temp_dir().join(format!("ts-pd-zero-watchdog-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "rdma",
        Duration::ZERO,
        Duration::from_secs(60),
        Duration::from_secs(120),
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    // Disabled is disabled: the oldest write is many budgets old by now.
    thread::sleep(Duration::from_secs(2));
    assert!(pair.prefill.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_stalled_writes"),
        0.0
    );
    let samples = transfer_labeled_samples(&directory, "tokenspeed:kv_transfer_stalled_writes");
    assert_eq!(samples.len(), 1, "{samples:?}");
    let labels = samples[0]["labels"].as_object().unwrap();
    assert!(labels.contains_key("rank"), "{labels:?}");
    assert_eq!(labels.len(), 3, "{labels:?}");
    library.release_writes();
}

#[test]
fn pages_never_acknowledged_are_reported_when_no_transport_can_fence_writers() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let pinned = Duration::from_secs(2);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-pinned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "ascend_direct",
        Duration::from_secs(60),
        // Far above the pinned budget: only that budget may end the drain.
        Duration::from_secs(60),
        pinned,
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    let cache_id = pair.decode.cache_id();
    // Before the pinned budget the pages are still only a pending drain.
    thread::sleep(pinned / 2);
    assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
    assert!(pair.decode.has_in_flight());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        0.0
    );
    thread::sleep(pinned);
    // `ascend_direct` deregistration is no write fence, so no revocation
    // could retire them: the pages are unreclaimable in this process, and the
    // rank reports them while it keeps serving. The frozen-round entry
    // reports them without a poll.
    pair.decode.observe();
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        1.0
    );
    assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        pair.decode.cache_id(),
        cache_id,
        "unexpected: a revocation replaced a transport that cannot fence its writers"
    );
    assert!(pair.prefill.has_in_flight());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms"),
        1.0
    );
    library.release_writes();
}

#[test]
fn a_revocation_that_cannot_start_still_reports_the_stalled_rooms() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let waiting = Duration::from_secs(2);
    let pinned = Duration::from_secs(4);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-cannot-start-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "rdma",
        Duration::from_secs(60),
        waiting,
        pinned,
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    let cache_id = pair.decode.cache_id();
    // Every revocation attempt now fails to create its fresh engine: the
    // transport fences, but this rank has nothing to fence with.
    library.fail_creates();
    let deadline = Instant::now() + pinned + waiting + Duration::from_secs(5);
    loop {
        assert!(
            Instant::now() < deadline,
            "a rank that cannot revoke never reported its pages"
        );
        assert!(pair.decode.poll(&mut mesh, &group).is_ok());
        if transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms") == 1.0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        pair.decode.cache_id(),
        cache_id,
        "unexpected: an engine was installed by a revocation that could not start"
    );
    library.release_writes();
}

#[test]
fn a_revocation_whose_deregistration_fails_still_reports_the_stalled_rooms() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let waiting = Duration::from_secs(2);
    let pinned = Duration::from_secs(4);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-unfenced-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "rdma",
        Duration::from_secs(60),
        waiting,
        pinned,
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    let cache_id = pair.decode.cache_id();
    // The cache moves to a fresh engine but stays registered with the one it
    // replaced, whose keys may still reach the pages.
    library.fail_unregistrations();
    let replaced_at = Instant::now() + waiting + Duration::from_secs(5);
    while pair.decode.cache_id() == cache_id {
        assert!(Instant::now() < replaced_at, "the revocation never ran");
        assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
        thread::sleep(Duration::from_millis(20));
    }
    // Past the pinned budget, the unfenced pages are reported.
    let deadline = Instant::now() + pinned + waiting + Duration::from_secs(5);
    loop {
        assert!(
            Instant::now() < deadline,
            "an unfenced revocation never reported its pages"
        );
        assert!(pair.decode.poll(&mut mesh, &group).is_ok());
        if transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms") == 1.0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    // The rank itself can never release its cache again, whatever the rooms do.
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_unreleasable"),
        1.0
    );
    library.release_writes();
}

#[test]
fn pinned_pages_only_report_them() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let pinned = Duration::from_secs(2);
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "ascend_direct",
        Duration::from_secs(60),
        Duration::from_secs(60),
        pinned,
        None,
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel(rid);
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed(rid.to_owned())
    );
    // Detect-only: past the bound the peer keeps serving and keeps reporting.
    thread::sleep(2 * pinned);
    assert!(pair.decode.poll(&mut mesh, &group).unwrap().is_empty());
    assert!(pair.decode.has_in_flight());
    let other = BootstrapInfo {
        room: 4343,
        ..pair.bootstrap.clone()
    };
    pair.decode.register("other", &other).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped("other".to_owned())
    );
    library.release_writes();
}

/// A rank-wide progress clock would let a room the rank keeps serving restart
/// an unreclaimable room's bound; the bound belongs to the room alone.
#[test]
fn another_rooms_progress_does_not_hide_a_pinned_room() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let pinned = Duration::from_secs(4);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-masked-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "ascend_direct",
        Duration::from_secs(60),
        Duration::from_secs(60),
        pinned,
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    prepare(&mut pair, "pinned", &mut mesh, &group);
    library.block_writes();
    pair.send("pinned", 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    pair.decode.cancel("pinned");
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Failed("pinned".to_owned())
    );
    // The Prefill side fails the room too; its write stays blocked, so it does
    // not stop.
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Failed("pinned".to_owned())
    );
    let failed_at = Instant::now();
    // Halfway through the bound another room registers and its cancellation is
    // acknowledged: the rank is moving, but not for the pinned room.
    thread::sleep(pinned / 2);
    prepare_room(&mut pair, "other", 4343, &mut mesh, &group);
    pair.decode.cancel("other");
    let cancel_at = Instant::now();
    // Wait for that acknowledgment first, so a slow machine fails with a
    // clear message instead of losing the event to the pinned error. The
    // Prefill rank acknowledges at once (it has nothing queued for the room).
    let acked_at = loop {
        if Instant::now() > cancel_at + Duration::from_secs(1) {
            panic!("the other room's cancellation was not acknowledged");
        }
        match pair.decode.poll(&mut mesh, &group) {
            Ok(events) => {
                if events
                    .iter()
                    .any(|event| *event == PdEvent::Stopped("other".to_owned()))
                {
                    break Instant::now();
                }
            }
            Err(error) => {
                panic!("the pinned room fired before the other room was acknowledged: {error:?}")
            }
        }
        thread::sleep(Duration::from_millis(20));
    };
    assert!(acked_at > failed_at, "the acknowledgment came first");
    let deadline = failed_at + 4 * pinned;
    loop {
        assert!(
            Instant::now() < deadline,
            "the pinned room was never reported while the rank kept serving"
        );
        assert!(pair.decode.poll(&mut mesh, &group).is_ok());
        if transfer_sample(&directory, "tokenspeed:kv_transfer_pinned_rooms") == 1.0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    // The bound is anchored at the pinned room's failure, not at the rank's
    // last progress: a clock fed by the other room would report a bound later.
    assert!(
        Instant::now() < acked_at + pinned - Duration::from_secs(1),
        "another room's acknowledgment restarted the pinned room's bound"
    );
    library.release_writes();
}

#[test]
fn a_stalled_write_only_reports_itself() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let budget = Duration::from_secs(2);
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-detected-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let mut pair = pair_for_recovery(
        library.path().to_path_buf(),
        &source,
        &destination,
        "rdma",
        budget,
        Duration::from_secs(60),
        Duration::from_secs(120),
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    let rid = "writing";
    prepare(&mut pair, rid, &mut mesh, &group);
    library.block_writes();
    pair.send(rid, 7, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    thread::sleep(budget + Duration::from_millis(300));
    // Detect-only: the rank keeps serving and reports the stalled write.
    assert!(pair.prefill.poll(&mut mesh, &group).unwrap().is_empty());
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_stalled_writes"),
        1.0
    );
    // Detect-only: the write is reported and left running.
    library.release_writes();
    // The write returned: the gauge falls back to zero on the next round.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        assert!(
            Instant::now() < deadline,
            "the gauge never fell back to zero"
        );
        // The diagnostics entry alone brings the gauge back down, as it must
        // in a frozen round.
        pair.prefill.observe();
        if transfer_sample(&directory, "tokenspeed:kv_transfer_stalled_writes") == 0.0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn room_end_metrics(name: &str, cancel_decode: Option<bool>) {
    let directory =
        std::env::temp_dir().join(format!("ts-pd-metrics-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair_on_port_with_metrics(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(120),
        None,
        0,
        "early",
        Some(metrics),
    );
    let (mut mesh, group) = single_rank();
    prepare(&mut pair, "r", &mut mesh, &group);
    transfer_one(&mut pair, "success", 777, &mut mesh, &group);
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:prefill_kv_handoff_seconds_count"),
        1.
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:decode_kv_wait_seconds_count"),
        1.
    );
    match cancel_decode {
        Some(true) => pair.decode.cancel("r"),
        Some(false) => pair.prefill.cancel("r"),
        None => {
            pair.prefill.abort_room("r", pair.bootstrap.room);
            pair.prefill.abort_room("r", pair.bootstrap.room);
        }
    }
    expect_cancelled(&mut pair.prefill, "r", &mut mesh, &group);
    expect_cancelled(&mut pair.decode, "r", &mut mesh, &group);
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_handoffs_total"),
        2.
    );
    assert_eq!(
        transfer_sample(&directory, "tokenspeed:kv_transfer_failures_total"),
        if cancel_decode.is_some() { 0.0 } else { 1.0 }
    );
}

#[test]
fn explicit_prefill_cancel_does_not_increment_transfer_failures() {
    room_end_metrics("prefill-cancel", Some(false));
}

#[test]
fn remote_decode_cancel_does_not_increment_transfer_failures() {
    room_end_metrics("decode-cancel", Some(true));
}

#[test]
fn a_failed_room_increments_transfer_failures_once() {
    room_end_metrics("failure", None);
}

fn run_replica<T: Send>(
    members: usize,
    run: impl Fn(usize, &mut ts_collective::Mesh, &ts_collective::Group) -> T + Sync,
) -> Vec<T> {
    let listeners: Vec<_> = (0..members)
        .map(|_| ts_collective::Listener::bind("127.0.0.1").unwrap())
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
                let run = &run;
                scope.spawn(move || {
                    let mut mesh = ts_collective::Mesh::connect(
                        rank,
                        listener,
                        addresses,
                        Duration::from_secs(5),
                    )
                    .unwrap();
                    let replica =
                        ts_collective::Group::new(0, (0..members).collect(), rank).unwrap();
                    run(rank, &mut mesh, &replica)
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    })
}

fn rank_metrics(
    name: &str,
    rank: usize,
) -> (
    std::path::PathBuf,
    std::sync::Arc<ts_metrics::KvTransferMetrics>,
) {
    let directory = std::env::temp_dir().join(format!(
        "ts-pd-replica-{name}-{rank}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let exporter = ts_metrics::Exporter::new(&ts_metrics::MetricsConfig {
        prometheus_dir: Some(directory.clone()),
        relay_endpoint: None,
    })
    .unwrap();
    let metrics = std::sync::Arc::new(ts_metrics::KvTransferMetrics::new(&exporter, "m", ""));
    (directory, metrics)
}

fn replica_end_metrics(cause: &str, members: usize, instrument_follower: bool) {
    let last = members - 1;
    let results = run_replica(members, |rank, mesh, replica| {
        let library = native::NativeLibrary::new();
        let (directory, metrics) = rank_metrics(&format!("{cause}-{members}"), rank);
        let source = pattern();
        let destination = vec![0u8; BYTES];
        let timeout = if rank == last && cause == "timeout" {
            Duration::ZERO
        } else {
            Duration::from_secs(120)
        };
        let mut pair = pair_on_port_with_metrics(
            library.path().to_path_buf(),
            &source,
            &destination,
            timeout,
            None,
            0,
            "early",
            (rank == 0 || instrument_follower).then_some(metrics),
        );
        pair.prefill.register("r", &pair.bootstrap).unwrap();
        // Only one rank has observed a terminal event when the real
        // collective runs; the other still waits for its manifest.
        if rank == 0 {
            match cause {
                "cancel" => pair.prefill.cancel("r"),
                "failure" => pair.prefill.abort_room("r", pair.bootstrap.room),
                "timeout" => {}
                _ => unreachable!(),
            }
        }
        // Fail two rooms in the same agreement, with different causes.
        let second = BootstrapInfo {
            room: pair.bootstrap.room + 1,
            ..pair.bootstrap.clone()
        };
        pair.prefill.register("second", &second).unwrap();
        pair.prefill.cancel("second");
        let events = pair.prefill.poll(mesh, replica).unwrap();
        assert_eq!(
            events,
            [
                PdEvent::Failed("r".into()),
                PdEvent::Stopped("r".into()),
                PdEvent::Failed("second".into()),
                PdEvent::Stopped("second".into())
            ]
        );
        assert!(pair.prefill.poll(mesh, replica).unwrap().is_empty());
        assert_eq!(
            transfer_sample(&directory, "tokenspeed:kv_handoffs_total"),
            if rank == 0 { 2. } else { 0. }
        );
        assert_eq!(
            transfer_samples(
                &directory,
                "tokenspeed:kv_handoffs_total",
                "handshake_failed"
            ),
            if rank == 0 && cause == "timeout" {
                1.
            } else {
                0.
            }
        );
        (
            transfer_sample(&directory, "tokenspeed:kv_transfer_failures_total"),
            transfer_sample(&directory, "tokenspeed:kv_transfer_timeouts_total"),
        )
    });
    let mut expected = vec![(0., 0.); members];
    match cause {
        "failure" => expected[0].0 = 1.,
        "timeout" if instrument_follower => expected[last].1 = 1.,
        "timeout" | "cancel" => {}
        _ => unreachable!(),
    }
    assert_eq!(results, expected);
}

#[test]
fn replica_cancel_propagation_does_not_invent_a_transfer_failure() {
    replica_end_metrics("cancel", 2, true);
}

#[test]
fn replica_timeout_propagation_keeps_timeout_separate_from_failure() {
    replica_end_metrics("timeout", 2, true);
}

#[test]
fn replica_failure_propagation_counts_only_the_rank_that_detected_it() {
    replica_end_metrics("failure", 2, true);
}

#[test]
fn an_uninstrumented_follower_reports_its_handshake_failure_through_the_replica_owner() {
    replica_end_metrics("timeout", 4, false);
}

#[test]
fn a_followers_native_write_failure_ends_the_request_on_every_rank_and_counts_once() {
    run_replica(4, |rank, mesh, replica| {
        let library = native::NativeLibrary::new();
        let (directory, metrics) = rank_metrics("write", rank);
        let source = pattern();
        let destination = vec![0u8; BYTES];
        // Only rank 2 lacks a registered destination for the second KV layer.
        // All four manifests are valid; the native transport rejects the write.
        let registered = if rank == 2 { PAGES[0].end } else { BYTES };
        let mut pair = pair_on_port_with_metrics(
            library.path().to_path_buf(),
            &source,
            &destination[..registered],
            Duration::from_secs(120),
            None,
            0,
            "early",
            Some(metrics),
        );
        let (mut local_mesh, local_group) = single_rank();
        prepare(&mut pair, "r", &mut local_mesh, &local_group);
        pair.send("r", 7, Vec::new()).unwrap();

        expect_cancelled(&mut pair.prefill, "r", mesh, replica);
        assert!(pair.prefill.poll(mesh, replica).unwrap().is_empty());
        let outcomes = "tokenspeed:kv_handoffs_total";
        let expected = if rank == 0 { 1.0 } else { 0.0 };
        assert_eq!(transfer_sample(&directory, outcomes), expected);
        assert_eq!(transfer_samples(&directory, outcomes, "failed"), expected);
        assert_eq!(
            transfer_sample(&directory, "tokenspeed:kv_transfer_failures_total"),
            if rank == 2 { 1.0 } else { 0.0 }
        );
    });
}
