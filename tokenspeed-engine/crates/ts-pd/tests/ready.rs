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

//! One prefill and two decode peers, using the synchronous native CPU
//! transport fixture. The target owns a different slot and different pages.

use std::{
    thread,
    time::{Duration, Instant},
};

use ts_pd::{
    layout::manifest::BlockTable,
    ready::{
        ControlMessageIdentity, ControlMessageKind, ControlNodeIdentity, ControlOperationIdentity,
        HandoffId, ReadyTransport,
    },
    BootstrapInfo, DecodeConfig, DecodePeer, PdEvent, TransferPeer,
};

#[path = "../src/tests_support.rs"]
mod native;
mod support;
use support::*;

fn until<T>(mut sample: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(value) = sample() {
            return value;
        }
        assert!(Instant::now() < deadline, "timed out waiting for peer");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn full_prompt_moves_to_new_pages_only_after_the_destination_device_fence() {
    exercise_handoff(Scenario::Transfer);
}

#[test]
fn late_first_write_cannot_touch_a_reused_session_and_reservation() {
    exercise_handoff(Scenario::Stale);
}

#[test]
fn unknown_native_retirement_keeps_the_source_registration_pinned() {
    exercise_handoff(Scenario::Unfenced);
}

#[derive(PartialEq)]
enum Scenario {
    Transfer,
    Stale,
    Unfenced,
    UnfencedRejectBootstrap,
    UnfencedRejectImport,
}

fn exercise_handoff(scenario: Scenario) {
    exercise_handoff_layout(scenario, layout, &[(1, 2), (2, 3), (3, 1)]);
}

fn exercise_handoff_layout(
    scenario: Scenario,
    make_layout: fn(Option<u64>) -> String,
    moved: &[(usize, usize)],
) {
    let library = native::NativeLibrary::new();
    let prefill = pattern();
    let landing = vec![0; BYTES];
    let execution = vec![0; BYTES];
    let key = || ts_pd::ready::ControlKey::new(&[19; 32]).unwrap();
    let mut pair = pair_configured_with_layout(
        library.path().into(),
        &prefill,
        &landing,
        Duration::from_secs(60),
        None,
        0,
        "early",
        None,
        Duration::from_secs(60),
        Some(key()),
        make_layout,
        false,
    );
    let base = execution.as_ptr() as u64;
    let (mut target, outbox) = DecodePeer::start(DecodeConfig {
        ready_control_port: Some(0),
        ready_write_tasks: 16,
        ready_control_key: Some(key()),
        peer: peer_config(library.path().into(), &execution),
        arena_base: base,
        layout: make_layout(Some(base)).into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout: Duration::from_secs(60),
        retirement_timeout: None,
        heartbeat_interval: Duration::from_secs(5),
        heartbeat_max_failures: 2,
    })
    .unwrap();
    let (mut mesh, group) = single_rank();
    let rid = "req";
    let bootstrap = BootstrapInfo {
        room: 99,
        ..pair.bootstrap.clone()
    };
    pair.decode.register(rid, &bootstrap).unwrap();
    pair.prefill.register(rid, &bootstrap).unwrap();
    pair.decode.track_landing(rid).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.into())
    );
    pair.admit(rid);
    assert!(pair.decode.landed_shard(rid).is_none());
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.into())
    );
    pair.send(rid, 77, vec![]).unwrap();
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Succeeded(rid.into())
    );
    pair.prefill_outbox.release_registration().unwrap();
    let PdEvent::RemotePrefillDone(done) = next_event(&mut pair.decode, &mut mesh, &group) else {
        panic!("no landing")
    };
    assert_eq!(done.bootstrap_token, 77);
    let source = pair.decode.landed_shard(rid).unwrap();

    let (host, port) = target.ready_transport().unwrap().control_address();
    push(
        port,
        vec![
            bytes::Bytes::from_static(b"DecodeReady/1"),
            bytes::Bytes::from_static(b"foreign payload"),
        ],
    );
    push(
        port,
        vec![
            bytes::Bytes::from_static(b"DecodeReady/1"),
            bytes::Bytes::from(vec![0; 32]),
            bytes::Bytes::from_static(b"wrong pool"),
        ],
    );
    let (sender_host, sender_port) = pair.decode.control_address();
    let identity = ControlMessageIdentity::new(
        ControlMessageKind::Unclassified,
        ControlNodeIdentity {
            instance: "transport-authentication-fixture".into(),
            host: sender_host,
            port: sender_port,
        },
        None,
        ControlOperationIdentity::Unclassified,
        b"claim",
    );
    pair.decode
        .send_control(&host, port, b"claim".to_vec(), identity)
        .unwrap();
    let received = until(|| {
        let frames = target.poll_control();
        (!frames.is_empty()).then_some(frames)
    });
    assert_eq!(received, vec![b"claim".to_vec()]);

    let op = HandoffId {
        rid: rid.into(),
        request_generation: 1,
        landing_id: "landing".into(),
        residency_id: 11,
        ready_generation: 1,
        claim_id: "claim".into(),
        executor_id: "execution".into(),
        reservation_id: 99,
    };
    target.begin_import(&op).unwrap();
    let mut rows = admission(rid);
    rows.request_pool_indices[0] = 19;
    rows.tables
        .insert("history".into(), BlockTable::from_rows(&[vec![2, 3, 1]], 3));
    outbox.stage_remote_prefill(rows.clone()).unwrap();
    assert!(target.take_import_slots().is_empty());
    outbox.hand_over_remote_prefill().unwrap();
    let (_, slot, destination) = target.take_import_slots().pop().unwrap();
    assert_eq!(slot, 19);
    assert!(target.take_import_slots().is_empty());
    assert!(outbox.release_registration().is_err());
    let bytes = source.validate_peer(&destination).unwrap();
    // Refused descriptors must leave the same target usable by the real write.
    let mut incomplete = destination.clone();
    let mut manifest =
        ts_pd::layout::manifest::Manifest::from_wire(incomplete.manifest.as_bytes()).unwrap();
    manifest.groups[0].block_ids.pop();
    incomplete.manifest = String::from_utf8(manifest.to_wire().unwrap()).unwrap();
    assert!(source.validate_peer(&incomplete).is_err());
    let mut incompatible = destination.clone();
    let mut contract: serde_json::Value = serde_json::from_str(&incompatible.layout).unwrap();
    contract["plan"]["fields"][0]["shape"] = serde_json::json!([128, 2]);
    incompatible.layout = serde_json::to_string(&contract).unwrap();
    assert!(source.validate_peer(&incompatible).is_err());
    let mut huge = source.clone();
    let mut manifest =
        ts_pd::layout::manifest::Manifest::from_wire(huge.manifest.as_bytes()).unwrap();
    manifest.prompt_len = i64::from(i32::MAX);
    huge.manifest = String::from_utf8(manifest.to_wire().unwrap()).unwrap();
    assert!(huge.validate_peer(&destination).is_err());
    assert!(pair.decode.poll_writes().is_empty());
    assert!(execution.iter().all(|&value| value == 0));
    let mut foreign = destination.clone();
    foreign.arena_base += 4096;
    assert!(pair
        .decode
        .start_write(op.clone(), source.clone(), foreign, bytes)
        .is_err());
    assert_eq!(bytes, moved.len() as u64 * 1024);
    let mut other_shard = destination.clone();
    other_shard.tp_rank = 1;
    assert!(source.validate_peer(&other_shard).is_err());
    assert!(pair
        .decode
        .start_write(op.clone(), source.clone(), destination.clone(), bytes - 1)
        .is_err());
    if scenario == Scenario::Stale {
        target.forget_ready(rid);
        // Reuse the historical native endpoint. D1 has never opened this
        // segment, so a cached remote-key rejection cannot save this write.
        for _ in 0..4 {
            outbox.release_registration().unwrap();
            outbox.restore_registration().unwrap();
            if target.session_id() == destination.session_id {
                break;
            }
        }
        assert_eq!(target.session_id(), destination.session_id);
        assert_ne!(target.cache_id(), destination.cache_id);
        let replacement = HandoffId {
            reservation_id: op.reservation_id + 1,
            ..op.clone()
        };
        target.begin_import(&replacement).unwrap();
        outbox.stage_remote_prefill(rows).unwrap();
        outbox.hand_over_remote_prefill().unwrap();
        let (_, _, fresh) = target.take_import_slots().pop().unwrap();
        assert_eq!(fresh.nonce_address, destination.nonce_address);
        assert_ne!(fresh.allocation_id, destination.allocation_id);
        assert!(pair
            .decode
            .validate_shards(&source, &destination, &replacement)
            .is_err());
        pair.decode
            .start_write(op, source, destination, bytes)
            .unwrap();
        let receipt = until(|| pair.decode.poll_writes().pop());
        assert_eq!(
            receipt.result.unwrap_err(),
            "retired Decode Ready destination allocation"
        );
        assert!(execution.iter().all(|&v| v == 0));
        return;
    }
    if matches!(
        scenario,
        Scenario::Unfenced | Scenario::UnfencedRejectBootstrap | Scenario::UnfencedRejectImport
    ) {
        library.fail_writes();
        pair.decode
            .start_write(op, source, destination, bytes)
            .unwrap();
        let receipt = until(|| pair.decode.poll_writes().pop());
        assert!(receipt.result.is_err());
        assert!(!receipt.retired);
        pair.decode.forget_ready(rid);
        assert!(pair.decode_outbox.release_registration().is_err());
        assert!(pair.decode.has_in_flight());
        if scenario == Scenario::UnfencedRejectBootstrap {
            let next = BootstrapInfo {
                room: 100,
                ..pair.bootstrap.clone()
            };
            let admitted = pair.decode.register("after-unknown-dma", &next);
            eprintln!("unknown DMA retirement: new Bootstrap register returned {admitted:?}");
            assert!(
                admitted.is_err(),
                "an unfenced native DMA must close new Bootstrap admission until recovery"
            );
        }
        if scenario == Scenario::UnfencedRejectImport {
            let next = HandoffId {
                rid: "after-unknown-dma".into(),
                request_generation: 1,
                landing_id: "another-landing".into(),
                residency_id: 12,
                ready_generation: 1,
                claim_id: "another-claim".into(),
                executor_id: "landing".into(),
                reservation_id: 100,
            };
            let admitted = pair.decode.begin_import(&next);
            eprintln!("unknown DMA retirement: new import reservation returned {admitted:?}");
            assert!(
                admitted.is_err(),
                "an unfenced native DMA must close new import admission until recovery"
            );
        }
        return;
    }
    library.block_writes();
    pair.decode
        .start_write(op.clone(), source.clone(), destination.clone(), bytes)
        .unwrap();
    let entered = library.wait_write_entered(Duration::from_secs(3));
    let duplicate = pair
        .decode
        .start_write(op.clone(), source.clone(), destination.clone(), bytes);
    let pending = pair.decode.poll_writes();
    let refused = pair.decode_outbox.release_registration();
    library.release_writes();
    assert!(entered);
    duplicate.unwrap();
    assert!(pending.is_empty());
    assert!(refused.is_err());
    let receipt = until(|| pair.decode.poll_writes().pop());
    assert_eq!(receipt.operation, op);
    assert_eq!(receipt.bytes, moved.len() as u64 * 1024);
    receipt.result.unwrap();
    for plane in [0usize, 2048] {
        for &(from, to) in moved {
            assert_eq!(
                &execution[plane + 512 * to..plane + 512 * (to + 1)],
                &prefill[plane + 512 * from..plane + 512 * (from + 1)]
            );
        }
        assert_eq!(&execution[plane..plane + 512], &[0u8; 512]);
    }
    pair.decode.forget_ready(rid);
    pair.decode_outbox.release_registration().unwrap();
    target.forget_ready(rid);
    outbox.release_registration().unwrap();
    outbox.restore_registration().unwrap();
    target.begin_import(&op).unwrap();
    outbox.stage_remote_prefill(rows).unwrap();
    outbox.hand_over_remote_prefill().unwrap();
    let replacement = target.take_import_slots().pop().unwrap().2;
    assert_ne!(replacement.allocation_id, destination.allocation_id);
    assert_ne!(replacement.cache_id, destination.cache_id);
    assert!(pair
        .decode
        .start_write(op, source, destination, bytes)
        .is_err());
    target.forget_ready(rid);
}

// Production validation ownership: validate_ts_failure_gates owns this tail
// and the Scenario branches used by these tests. See tests/READY_FAILURE_GATES.md.

#[test]
fn production_gate_unknown_dma_rejects_new_bootstrap() {
    exercise_handoff(Scenario::UnfencedRejectBootstrap);
}

#[test]
fn production_gate_unknown_dma_rejects_new_import() {
    exercise_handoff(Scenario::UnfencedRejectImport);
}

#[test]
fn production_evidence_native_writer_capacity_is_retryable_before_claim() {
    const REQUESTS: usize = 17;
    const PAGE_BYTES: usize = 512;
    let library = native::NativeLibrary::new();
    let prefill = pattern();
    let landing = vec![0; BYTES];
    let plane_bytes = (REQUESTS * 3 + 1) * PAGE_BYTES;
    let execution = vec![0; plane_bytes * 2];
    let key = || ts_pd::ready::ControlKey::new(&[19; 32]).unwrap();
    let mut pair = pair_configured(
        library.path().into(),
        &prefill,
        &landing,
        Duration::from_secs(60),
        None,
        0,
        "early",
        None,
        Duration::from_secs(60),
        Some(key()),
        false,
    );
    let base = execution.as_ptr() as u64;
    let mut target_layout: serde_json::Value = serde_json::from_str(&layout(Some(base))).unwrap();
    target_layout["plan"]["num_lcm_blocks"] = (REQUESTS * 3).into();
    target_layout["plan"]["groups"][0]["page_count"] = (REQUESTS * 3 + 1).into();
    target_layout["plan"]["planes"][1]["arena_offset_bytes"] = plane_bytes.into();
    target_layout["field_addresses"]["layer.1.kv"] = (base + plane_bytes as u64).into();
    let (mut target, outbox) = DecodePeer::start(DecodeConfig {
        ready_control_port: Some(0),
        ready_write_tasks: 16,
        ready_control_key: Some(key()),
        peer: peer_config(library.path().into(), &execution),
        arena_base: base,
        layout: serde_json::to_vec(&target_layout).unwrap(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout: Duration::from_secs(60),
        retirement_timeout: None,
        heartbeat_interval: Duration::from_secs(5),
        heartbeat_max_failures: 2,
    })
    .unwrap();
    let (mut mesh, group) = single_rank();
    let mut jobs = Vec::new();
    for index in 0..REQUESTS {
        let rid = format!("writer-{index}");
        let bootstrap = BootstrapInfo {
            room: 100 + index as u64,
            ..pair.bootstrap.clone()
        };
        pair.decode.register(&rid, &bootstrap).unwrap();
        pair.prefill.register(&rid, &bootstrap).unwrap();
        pair.decode.track_landing(&rid).unwrap();
        assert_eq!(
            next_event(&mut pair.decode, &mut mesh, &group),
            PdEvent::Bootstrapped(rid.clone())
        );
        // The source requests share the same immutable prompt snapshot;
        // all P writes finish before any D-to-D writer starts.
        pair.admit(&rid);
        assert_eq!(
            next_event(&mut pair.prefill, &mut mesh, &group),
            PdEvent::Bootstrapped(rid.clone())
        );
        pair.send(&rid, 77, vec![]).unwrap();
        assert_eq!(
            next_event(&mut pair.prefill, &mut mesh, &group),
            PdEvent::Succeeded(rid.clone())
        );
        assert!(matches!(
            next_event(&mut pair.decode, &mut mesh, &group),
            PdEvent::RemotePrefillDone(_)
        ));
        let source = pair.decode.landed_shard(&rid).unwrap();
        let operation = HandoffId {
            rid: rid.clone(),
            request_generation: 1,
            landing_id: "landing".into(),
            residency_id: 1 + index as u64,
            ready_generation: 1,
            claim_id: format!("claim-{index}"),
            executor_id: "execution".into(),
            reservation_id: 1 + index as u64,
        };
        target.begin_import(&operation).unwrap();
        let mut rows = admission(&rid);
        rows.request_pool_indices[0] = index as i32;
        rows.tables.insert(
            "history".into(),
            BlockTable::from_rows(
                &[((index * 3 + 1)..=(index * 3 + 3))
                    .map(|page| page as i64)
                    .collect::<Vec<_>>()],
                3,
            ),
        );
        outbox.stage_remote_prefill(rows).unwrap();
        outbox.hand_over_remote_prefill().unwrap();
        let (_, _, destination) = target.take_import_slots().pop().unwrap();
        assert_eq!(source.validate_peer(&destination).unwrap(), 3072);
        jobs.push((operation, source, destination));
    }
    library.block_writes();
    let byte_budget = (REQUESTS as u64) * 3072;
    let mut submissions = Vec::new();
    for (operation, source, destination) in &jobs {
        submissions.push(pair.decode.start_write(
            operation.clone(),
            source.clone(),
            destination.clone(),
            byte_budget,
        ));
    }
    let entered = library.wait_write_entered(Duration::from_secs(3));
    let pending = pair.decode.poll_writes();
    // Release the owned native fixture before asserting so a failure cannot
    // leave its writer threads blocked while the peers are dropped.
    library.release_writes();
    assert!(entered);
    assert!(pending.is_empty());
    assert!(submissions[..16].iter().all(Result::is_ok));
    assert_eq!(submissions[16], Err("Decode Ready writer limit".into()));
    eprintln!(
        "native writer capacity: 16 accepted; 17th rejected with writer limit; byte budget fits 17"
    );
    let mut receipts = Vec::new();
    until(|| {
        receipts.extend(pair.decode.poll_writes());
        (receipts.len() == 16).then_some(())
    });
    assert!(receipts
        .iter()
        .all(|receipt| receipt.retired && receipt.result.is_ok()));
    let (operation, source, destination) = &jobs[16];
    pair.decode
        .start_write(
            operation.clone(),
            source.clone(),
            destination.clone(),
            byte_budget,
        )
        .unwrap();
    let receipt = until(|| pair.decode.poll_writes().pop());
    assert!(receipt.retired);
    receipt.result.unwrap();
    for index in 0..REQUESTS {
        for (source_plane, target_plane) in [(0, 0), (2048, plane_bytes)] {
            let first_page = index * 3 + 1;
            assert_eq!(
                &execution[target_plane + first_page * PAGE_BYTES
                    ..target_plane + (first_page + 3) * PAGE_BYTES],
                &prefill[source_plane + PAGE_BYTES..source_plane + 4 * PAGE_BYTES]
            );
        }
    }
    for (operation, _, _) in jobs {
        pair.decode.forget_ready(&operation.rid);
        target.forget_ready(&operation.rid);
    }
    pair.decode_outbox.release_registration().unwrap();
    outbox.release_registration().unwrap();
    eprintln!("native writer capacity: retired tasks freed capacity; retry copied the 17th destination correctly");
}

fn sliding_layout(base: Option<u64>) -> String {
    let mut value: serde_json::Value = serde_json::from_str(&layout(base)).unwrap();
    let group = &mut value["group_specs"][0];
    group["attn_kind"] = "sliding_window".into();
    group["sliding_window_tokens"] = 18.into();
    serde_json::to_string(&value).unwrap()
}
fn sliding_sink_layout(base: Option<u64>) -> String {
    let mut value: serde_json::Value = serde_json::from_str(&sliding_layout(base)).unwrap();
    value["group_specs"][0]["sliding_window_tokens"] = 16.into();
    value["group_specs"][0]["sink_tokens"] = 16.into();
    serde_json::to_string(&value).unwrap()
}
fn state_layout(base: Option<u64>) -> String {
    let mut value: serde_json::Value = serde_json::from_str(&layout(base)).unwrap();
    let group = &mut value["group_specs"][0];
    group["attn_kind"] = "state".into();
    group["rows_per_page"] = serde_json::Value::Null;
    group["entry_stride_tokens"] = serde_json::Value::Null;
    group["transfer_policy"] = "latest_snapshot".into();
    serde_json::to_string(&value).unwrap()
}
#[test]
fn sliding_ready_retains_the_native_window_and_moves_only_its_pages() {
    exercise_handoff_layout(Scenario::Transfer, sliding_layout, &[(2, 3), (3, 1)]);
}
#[test]
fn sliding_sink_ready_moves_disjoint_sink_and_tail_without_duplicate_pages() {
    exercise_handoff_layout(Scenario::Transfer, sliding_sink_layout, &[(1, 2), (3, 1)]);
}
#[test]
fn recurrent_ready_moves_the_native_live_snapshot_into_the_new_slot() {
    exercise_handoff_layout(Scenario::Transfer, state_layout, &[(2, 3)]);
}

fn replayable_sliding_layout(base: Option<u64>) -> String {
    let mut value: serde_json::Value = serde_json::from_str(&sliding_layout(base)).unwrap();
    value["group_specs"][0]["replayable"] = true.into();
    serde_json::to_string(&value).unwrap()
}
#[test]
fn replayable_ready_moves_the_complete_retained_endpoint_without_prefix_replay() {
    exercise_handoff_layout(
        Scenario::Transfer,
        replayable_sliding_layout,
        &[(2, 3), (3, 1)],
    );
}
