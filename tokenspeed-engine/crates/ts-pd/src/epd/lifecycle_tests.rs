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

//! CPU regressions through real EPD peers, bootstrap HTTP and control sockets.
//! Only the native RDMA engine is replaced by a host-memory copy fixture.

use super::*;
use crate::{
    bootstrap::{BootstrapServer, Registry},
    control::{EmbeddingItem, EmbeddingReceiver, LandedItem},
    epd::receiver::{PoolRegion, Receiver, ReceiverConfig},
    tests_support::NativeLibrary,
};

const BYTES: usize = 256;

fn wait(mut ready: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < until, "EPD operation did not progress");
        thread::sleep(Duration::from_millis(2));
    }
}

fn peer(library: &NativeLibrary, regions: Vec<(usize, usize)>) -> PeerConfig {
    PeerConfig {
        library: library.path().to_path_buf(),
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank: 0,
        metrics: None,
    }
}

fn sender(library: &NativeLibrary, source: &[u8]) -> (BootstrapServer, Sender) {
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let sender = Sender::start(SenderConfig {
        peer: peer(library, vec![(source.as_ptr() as usize, source.len())]),
        bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
        tp_size: 1,
        bootstrap_timeout: Duration::from_secs(60),
        transfer_workers: 1,
    })
    .unwrap();
    (server, sender)
}

fn receiver(library: &NativeLibrary, pool: &[u8], timeout: Duration, tp_size: i64) -> Receiver {
    receiver_rank(library, pool, timeout, tp_size, 0, false)
}

fn receiver_rank(
    library: &NativeLibrary,
    pool: &[u8],
    timeout: Duration,
    tp_size: i64,
    tp_rank: i64,
    shard: bool,
) -> Receiver {
    Receiver::start_standalone(
        ReceiverConfig {
            tp_size,
            tp_rank,
            hidden: 1,
            num_deepstack: 0,
            dtype: "torch.uint8".to_owned(),
            element_size: 1,
            shard,
            pool: Some(PoolRegion {
                base: pool.as_ptr() as u64,
                slot_bytes: pool.len() as u64,
                slots: 1,
            }),
            deepstack_pool: None,
            timeout,
        },
        peer(library, Vec::new()),
    )
    .unwrap()
}

fn item(server: &BootstrapServer, room: u64) -> EmbeddingItem {
    EmbeddingItem {
        index: 0,
        host: "127.0.0.1".to_owned(),
        port: server.port(),
        room,
        rows: BYTES as i64,
    }
}

fn chunk(source: &[u8], room: u64) -> EmbeddingChunk {
    EmbeddingChunk {
        room,
        source: source.as_ptr() as u64,
        rows: BYTES as i64,
        hidden: 1,
        dtype: "torch.uint8".to_owned(),
        nbytes: BYTES as u64,
        deepstack_source: 0,
        deepstack_width: 0,
        deepstack_nbytes: 0,
        rvq_bytes: None,
    }
}

fn publish(receiver: &mut Receiver, sender: &Sender, room: u64) -> TransferInfo {
    wait(|| {
        receiver.poll();
        sender
            .shared
            .state()
            .rooms
            .get(&room)
            .is_some_and(|entry| !entry.infos.is_empty())
    });
    sender.shared.state().rooms[&room]
        .infos
        .values()
        .next()
        .unwrap()
        .clone()
}

/// Poll until the codes read `want`, returning every item handed since the
/// call began.
fn poll_until(receiver: &mut Receiver, want: &[i64]) -> Vec<LandedItem> {
    let until = Instant::now() + Duration::from_secs(10);
    let mut landed = Vec::new();
    loop {
        let received = receiver.poll();
        landed.extend(received.landed.into_iter().flat_map(|batch| batch.items));
        if received.codes == want {
            return landed;
        }
        assert!(Instant::now() < until, "EPD operation did not progress");
        thread::sleep(Duration::from_millis(2));
    }
}

fn land(receiver: &mut Receiver) {
    let landed = poll_until(receiver, &[2]);
    receiver.settle(&[2]);
    assert_eq!(landed.len(), 1);
    assert_eq!(landed[0].slot, Some(0));
}

fn fail_receive(receiver: &mut Receiver) {
    poll_until(receiver, &[0]);
    receiver.settle(&[0]);
}

#[test]
fn a_queued_write_cannot_overwrite_a_slot_before_its_retirement() {
    let library = NativeLibrary::new();
    let source = [vec![0x41; BYTES], vec![0x42; BYTES]].concat();
    let (server, mut sender) = sender(&library, &source);
    let blocker_pool = vec![0; BYTES];
    let pool = vec![0x5a; BYTES];
    let mut blocker = receiver(&library, &blocker_pool, Duration::from_secs(60), 1);
    let mut prefill = receiver(&library, &pool, Duration::from_secs(2), 1);
    library.block_writes();
    blocker.stage("blocker", &[item(&server, 1)]);
    assert!(sender.begin(1));
    publish(&mut blocker, &sender, 1);
    sender.send(chunk(&source, 1));
    assert!(library.wait_write_entered(Duration::from_secs(5)));

    prefill.stage("A", &[item(&server, 2)]);
    assert!(sender.begin(2));
    publish(&mut prefill, &sender, 2);
    sender.send(chunk(&source, 2));
    fail_receive(&mut prefill);
    wait(|| sender.shared.state().rooms[&2].cancelled);
    // The worker is still held on room 1; A is queued behind it. Elapsed
    // time never releases a slot, however long the wait: only the writer's
    // retirement does.
    thread::sleep(Duration::from_secs(11));
    assert!(prefill.awaiting_release());
    prefill.stage("B", &[item(&server, 3)]);
    assert!(sender.begin(3));
    sender.send(chunk(&source[BYTES..], 3));
    assert_eq!(prefill.poll().codes, vec![1]);
    assert!(pool.iter().all(|&byte| byte == 0x5a));
    assert!(!sender.shared.state().rooms[&3].complete());

    library.release_writes();
    land(&mut blocker);
    // A must be skipped, even though its saved address is still registered.
    wait(|| sender.shared.state().rooms[&2].concluded);
    assert!(pool.iter().all(|&byte| byte == 0x5a));
    land(&mut prefill);
    assert_eq!(pool, source[BYTES..]);
    assert!(sender.concluded().contains(&2));
    blocker.release(&[0]);
    prefill.release(&[0]);
    assert!(!prefill.awaiting_release());
}

#[test]
fn an_executing_write_pins_its_destination_until_it_retires() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_millis(250), 1);
    library.block_writes();
    prefill.stage("A", &[item(&server, 7)]);
    assert!(sender.begin(7));
    publish(&mut prefill, &sender, 7);
    sender.send(chunk(&source, 7));
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    fail_receive(&mut prefill);
    wait(|| sender.shared.state().rooms[&7].cancelled);
    assert!(prefill.awaiting_release());
    assert!(sender.concluded().is_empty());
    assert!(pool.iter().all(|&byte| byte == 0x5a));
    library.release_writes();
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
    assert_eq!(pool, source);
    assert_eq!(sender.concluded(), vec![7]);
}

#[test]
fn cancellation_during_encoding_waits_for_the_source_handoff() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_millis(250), 1);
    prefill.stage("encoding", &[item(&server, 8)]);
    assert!(sender.begin(8));
    let info = publish(&mut prefill, &sender, 8);
    fail_receive(&mut prefill);
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
    assert!(sender.concluded().is_empty());
    // Even a duplicate cancellation must not conclude the still-encoding admission.
    sender.shared.handle(&info.cancel_frames(), &sender.queues);
    assert!(sender.concluded().is_empty());
    sender.send(chunk(&source, 8));
    assert_eq!(sender.concluded(), vec![8]);
    assert!(!sender.begin(8));
    assert!(pool.iter().all(|&byte| byte == 0x5a));
}

#[test]
fn cancellation_retires_a_chunk_waiting_for_the_rest_of_its_fanout() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_millis(250), 2);
    prefill.stage("partial-fanout", &[item(&server, 9)]);
    assert!(sender.begin(9));
    publish(&mut prefill, &sender, 9);
    sender.send(chunk(&source, 9));
    fail_receive(&mut prefill);
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
    assert_eq!(sender.concluded(), vec![9]);
    assert!(pool.iter().all(|&byte| byte == 0x5a));
}

#[test]
fn a_native_write_error_does_not_acknowledge_retirement() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.stage("uncertain", &[item(&server, 10)]);
    assert!(sender.begin(10));
    let info = publish(&mut prefill, &sender, 10);
    sender.send(EmbeddingChunk {
        source: 0,
        ..chunk(&source, 10)
    });
    fail_receive(&mut prefill);
    wait(|| !sender.shared.state().rooms[&10].uncertain.is_empty());
    sender.shared.handle(&info.cancel_frames(), &sender.queues);
    // No error return or amount of retrying is a DMA fence.
    for _ in 0..3 {
        sender.shared.handle(&info.cancel_frames(), &sender.queues);
        prefill.release(&[]);
        assert!(prefill.awaiting_release());
        assert!(sender.concluded().is_empty());
    }
    assert!(pool.iter().all(|&byte| byte == 0x5a));
}

#[test]
fn sender_unsafe_retirement_timeout_reclaims_both_sides_after_write_error() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    sender.shared.state().unsafe_retirement_timeout = Some(Duration::from_millis(150));
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.stage("uncertain-sender-timeout", &[item(&server, 110)]);
    assert!(sender.begin(110));
    publish(&mut prefill, &sender, 110);
    sender.send(EmbeddingChunk {
        source: 0,
        ..chunk(&source, 110)
    });
    fail_receive(&mut prefill);
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
    assert_eq!(sender.concluded(), vec![110]);
    // Both E's send slot and P's single receive slot are reusable for a fresh request.
    prefill.stage("fresh-after-sender-timeout", &[item(&server, 111)]);
    assert!(sender.begin(111));
    publish(&mut prefill, &sender, 111);
    sender.send(chunk(&source, 111));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
    assert!(!prefill.awaiting_release());
}

#[test]
fn receiver_unsafe_retirement_timeout_reclaims_stalled_slot_without_sender_ack() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.set_unsafe_retirement_timeout(Some(Duration::from_millis(150)));
    prefill.stage("uncertain-receiver-timeout", &[item(&server, 112)]);
    assert!(sender.begin(112));
    publish(&mut prefill, &sender, 112);
    sender.send(EmbeddingChunk {
        source: 0,
        ..chunk(&source, 112)
    });
    fail_receive(&mut prefill);
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
    // Sender never opted in, so E still keeps room 112 unconcluded while P reclaimed its slot
    // and keeps a slotless Retiring lease so Cancel retries continue until E acknowledges.
    assert!(sender.concluded().is_empty());
    assert!(prefill.has_slotless_retiring(112));
    prefill.stage("fresh-after-receiver-timeout", &[item(&server, 113)]);
    assert!(sender.begin(113));
    publish(&mut prefill, &sender, 113);
    sender.send(chunk(&source, 113));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
    assert!(!prefill.awaiting_release());
}

enum FanoutFailure {
    NativeError,
    JobUnwind,
}

fn partial_fanout_failure(shard: bool, cancel_during_write: bool, failure: FanoutFailure) {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pools = [vec![0x5a; BYTES], vec![0x5a; BYTES]];
    let mut receivers: Vec<_> = pools
        .iter()
        .enumerate()
        .map(|(rank, pool)| {
            receiver_rank(
                &library,
                pool,
                Duration::from_secs(60),
                2,
                rank as i64,
                shard,
            )
        })
        .collect();
    assert!(sender.begin(40));
    for receiver in &mut receivers {
        receiver.stage("partial-failure", &[item(&server, 40)]);
    }
    wait(|| {
        for receiver in &mut receivers {
            receiver.poll();
        }
        sender.shared.state().rooms[&40].complete()
    });
    let infos: Vec<_> = pools
        .iter()
        .map(|pool| {
            sender.shared.state().rooms[&40]
                .infos
                .values()
                .find(|info| info.embedding_ptr == pool.as_ptr() as u64)
                .unwrap()
                .clone()
        })
        .collect();
    let unwinding = match failure {
        FanoutFailure::NativeError => {
            library.fail_writes_to(&infos[1].session_id);
            library.block_writes();
            sender.send(chunk(&source, 40));
            assert!(library.wait_writes_entered(2, Duration::from_secs(5)));
            None
        }
        FanoutFailure::JobUnwind => {
            // Hold the real queued job at the unavailable device boundary.
            // One native copy completes; its sibling is still uncertain
            // when the worker unwinds and drops the job.
            let (queue, jobs) = mpsc::channel();
            let queues = std::mem::replace(&mut sender.queues, Arc::new(vec![queue]));
            sender.send(chunk(&source, 40));
            sender.queues = queues;
            let mut job = jobs.recv().unwrap();
            let successful = job.infos.iter().position(|info| info == &infos[0]).unwrap();
            sender
                .shared
                .transfer(
                    &job.chunk,
                    &job.infos[successful..successful + 1],
                    &mut job.safe[successful..successful + 1],
                )
                .unwrap();
            job.safe[1 - successful] = false;
            Some(job)
        }
    };
    if cancel_during_write {
        for receiver in &mut receivers {
            receiver.settle(&[0]);
        }
        wait(|| sender.shared.state().rooms[&40].cancellation_replies.len() == 2);
    }
    if let Some(job) = unwinding {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _job = job;
            panic!("the transfer worker unwound with an uncertain native write");
        }));
        assert!(result.is_err());
    } else {
        library.release_writes();
    }
    wait(|| !sender.shared.state().rooms[&40].sending);
    if !cancel_during_write {
        // No cancellation has fenced replay yet: success must retire only
        // its own lease even though the overall room failed.
        assert!(sender.shared.state().retired(&infos[0]));
        assert!(!sender.shared.state().retired(&infos[1]));
        for receiver in &mut receivers {
            fail_receive(receiver);
        }
    }
    wait(|| {
        receivers[0].release(&[]);
        !receivers[0].awaiting_release()
    });
    receivers[1].release(&[]);
    assert!(receivers[1].awaiting_release());
    assert!(
        sender.concluded().is_empty(),
        "the shared source is still uncertain"
    );
    let written = if shard { BYTES / 2 } else { BYTES };
    assert_eq!(&pools[0][..written], &source[..written]);
    assert!(pools[0][written..].iter().all(|&byte| byte == 0x5a));
    assert!(pools[1].iter().all(|&byte| byte == 0x5a));

    // Repeated and delayed cancellations must use the per-session fence too.
    // The safe receiver can publish the same physical slot with a new lease.
    receivers[0].stage("fresh", &[item(&server, 41)]);
    let fresh = publish(&mut receivers[0], &sender, 41);
    assert_eq!(fresh.embedding_ptr, infos[0].embedding_ptr);
    assert!(fresh.generation > infos[0].generation);
    for _ in 0..3 {
        for info in &infos {
            sender.shared.handle(&info.cancel_frames(), &sender.queues);
        }
        receivers[1].release(&[]);
        assert!(receivers[1].awaiting_release());
        assert_eq!(receivers[0].poll().codes, vec![1]);
        assert!(sender.concluded().is_empty());
    }
    receivers[0].settle(&[0]);
    wait(|| {
        receivers[0].release(&[]);
        !receivers[0].awaiting_release()
    });
}

#[test]
fn a_failed_fanout_session_does_not_pin_successful_destinations() {
    partial_fanout_failure(false, false, FanoutFailure::NativeError);
}

#[test]
fn a_failed_fanout_shard_retires_other_sessions_waiting_for_cancellation() {
    partial_fanout_failure(true, true, FanoutFailure::NativeError);
}

#[test]
fn an_unwinding_fanout_job_retires_its_completed_destinations() {
    partial_fanout_failure(false, true, FanoutFailure::JobUnwind);
}

#[test]
fn duplicate_rooms_do_not_replace_the_original_receive_or_admission() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    let original = item(&server, 11);
    prefill.stage("first-pd-request", std::slice::from_ref(&original));
    prefill.stage("second-pd-request", std::slice::from_ref(&original));
    prefill.stage("two-items", &[item(&server, 12), item(&server, 12)]);
    assert_eq!(prefill.poll().codes, vec![1, 0, 0]);
    prefill.settle(&[1, 0, 0]);
    assert!(sender.begin(11));
    assert!(!sender.begin(11));
    publish(&mut prefill, &sender, 11);
    sender.send(chunk(&source, 11));
    land(&mut prefill);
    wait(|| sender.shared.state().rooms[&11].concluded);
    // The old completion has not yet been consumed: do not let another
    // encode admission replace the one that completion will free.
    assert!(!sender.begin(11));
    assert_eq!(sender.concluded(), vec![11]);
    assert_eq!(pool, source);
    prefill.release(&[0]);
    assert!(sender.begin(11));
    sender.fail(11, "end test");
    assert_eq!(sender.concluded(), vec![11]);
}

#[test]
fn delayed_destinations_and_cancellations_cannot_revive_a_retired_lease() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.stage("old", &[item(&server, 13)]);
    assert!(sender.begin(13));
    let old = publish(&mut prefill, &sender, 13);
    sender.send(chunk(&source, 13));
    land(&mut prefill);
    wait(|| sender.shared.state().rooms[&13].concluded);
    assert_eq!(sender.concluded(), vec![13]);
    prefill.release(&[0]);
    // Replays must be fenced before a fresh destination arrives too.
    sender.shared.handle(&old.to_frames(), &sender.queues);
    prefill.stage("new", &[item(&server, 13)]);
    assert!(sender.begin(13));
    let new = publish(&mut prefill, &sender, 13);
    assert_ne!(old.generation, new.generation);
    sender.shared.handle(&old.to_frames(), &sender.queues);
    sender.shared.handle(&old.cancel_frames(), &sender.queues);
    assert!(!sender.shared.state().rooms[&13].cancelled);
    assert_eq!(sender.shared.state().rooms[&13].infos[&new.session_id], new);
    sender.shared.reply(&old, Some(TransferPoll::Success));
    let mut wrong_receiver = new.clone();
    wrong_receiver.receiver_id = "previous-incarnation".to_owned();
    sender
        .shared
        .reply(&wrong_receiver, Some(TransferPoll::Success));
    let _ = sender.shared.transport.sockets().send(
        &new.endpoint,
        new.port,
        Reply::new(&new, 99, Some(TransferPoll::Success)).to_frames(),
    );
    thread::sleep(Duration::from_millis(100));
    assert_eq!(prefill.poll().codes, vec![1]);
    sender.send(chunk(&source, 13));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
}

/// A cancellation for a lease whose write already retired acknowledges only
/// that lease: every session was told success, so a delayed cancel must not
/// fail a sibling's valid rows.
#[test]
fn a_cancel_after_a_successful_write_does_not_fail_the_other_receivers() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.stage("a", &[item(&server, 16)]);
    assert!(sender.begin(16));
    let info = publish(&mut prefill, &sender, 16);
    sender.send(chunk(&source, 16));
    land(&mut prefill);
    wait(|| sender.shared.state().rooms[&16].concluded);
    sender.shared.handle(&info.cancel_frames(), &sender.queues);
    assert!(
        !sender.shared.state().rooms[&16].cancelled,
        "a delayed cancellation failed an already-written room"
    );
}

#[test]
fn conflicting_destinations_cannot_replace_a_live_session() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    prefill.stage("original", &[item(&server, 14)]);
    assert!(sender.begin(14));
    let original = publish(&mut prefill, &sender, 14);
    let mut conflicting = original.clone();
    conflicting.embedding_ptr += 8;
    conflicting.generation += 1;
    sender
        .shared
        .handle(&conflicting.to_frames(), &sender.queues);
    sender
        .shared
        .handle(&conflicting.cancel_frames(), &sender.queues);
    assert_eq!(
        sender.shared.state().rooms[&14].infos[&original.session_id],
        original
    );
    assert!(!sender.shared.state().rooms[&14].cancelled);
    sender.send(chunk(&source, 14));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
}

#[test]
fn cancel_before_destination_and_duplicate_cancel_are_idempotent() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (_server, mut sender) = sender(&library, &source);
    let info = TransferInfo {
        room: 15,
        receiver_id: "receiver".to_owned(),
        generation: 1,
        http_port: None,
        endpoint: "127.0.0.1".to_owned(),
        port: sender.port(),
        session_id: "unused".to_owned(),
        embedding_ptr: 0x1000,
        deepstack_ptr: 0,
        rows: BYTES as i64,
        hidden: 1,
        dtype: "torch.uint8".to_owned(),
        has_deepstack: false,
        fanout: 1,
        row_start: 0,
        span: BYTES as i64,
    };
    sender.shared.handle(&info.cancel_frames(), &sender.queues);
    sender.shared.handle(&info.cancel_frames(), &sender.queues);
    assert!(sender.begin(15));
    sender.shared.handle(&info.to_frames(), &sender.queues);
    sender.send(chunk(&source, 15));
    assert!(!sender.shared.state().rooms[&15].sending);
    sender.fail(15, "end test");
    assert_eq!(sender.concluded(), vec![15]);
}

/// Exercise the same replica-MIN decision as the control loop: a timeout
/// fails every P rank, while retirement still belongs to each rank's writer.
fn parallel_cancellation(encode_tp: usize, prefill_tp: usize, shard: bool, rows: i64) {
    let libraries: Vec<_> = (0..encode_tp).map(|_| NativeLibrary::new()).collect();
    let sources: Vec<_> = (0..encode_tp)
        .map(|rank| {
            [
                vec![0x41 + rank as u8; BYTES],
                vec![0x61 + rank as u8; BYTES],
            ]
            .concat()
        })
        .collect();
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let mut senders: Vec<_> = (0..encode_tp)
        .map(|rank| {
            let mut config = peer(
                &libraries[rank],
                vec![(sources[rank].as_ptr() as usize, sources[rank].len())],
            );
            config.engine_rank = rank as i64;
            Sender::start(SenderConfig {
                peer: config,
                bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
                tp_size: encode_tp as i64,
                bootstrap_timeout: Duration::from_secs(60),
                transfer_workers: 1,
            })
            .unwrap()
        })
        .collect();
    let pools: Vec<_> = (0..prefill_tp).map(|_| vec![0x5a; BYTES]).collect();
    let mut receivers: Vec<_> = (0..prefill_tp)
        .map(|rank| {
            receiver_rank(
                &libraries[rank / (prefill_tp / encode_tp)],
                &pools[rank],
                Duration::from_secs(2),
                prefill_tp as i64,
                rank as i64,
                shard,
            )
        })
        .collect();
    let make_item = |room| EmbeddingItem {
        rows,
        ..item(&server, room)
    };
    let make_chunk = |source: &[u8], room| EmbeddingChunk {
        rows,
        nbytes: rows as u64,
        ..chunk(source, room)
    };
    let fanout = prefill_tp / encode_tp;
    libraries[0].block_writes();
    for sender in &mut senders {
        assert!(sender.begin(20));
        assert!(!sender.begin(20));
    }
    for receiver in &mut receivers {
        receiver.stage("original", &[make_item(20)]);
        receiver.stage("duplicate", &[make_item(20)]);
        receiver.stage("duplicate-items", &[make_item(21), make_item(21)]);
        assert_eq!(receiver.poll().codes, vec![1, 0, 0]);
        receiver.settle(&[1, 0, 0]);
    }
    wait(|| {
        for receiver in &mut receivers {
            receiver.poll();
        }
        senders
            .iter()
            .all(|sender| sender.shared.state().rooms[&20].complete())
    });
    let blocked_infos: Vec<_> = senders[0].shared.state().rooms[&20]
        .infos
        .values()
        .cloned()
        .collect();
    for (rank, sender) in senders.iter_mut().enumerate() {
        sender.send(make_chunk(&sources[rank], 20));
    }
    assert!(libraries[0].wait_write_entered(Duration::from_secs(5)));
    // A successful writer may finish before another E rank's blocked write.
    wait(|| {
        receivers.iter_mut().enumerate().all(|(rank, receiver)| {
            let code = receiver.poll().codes[0];
            rank < fanout || code == 2
        })
    });
    wait(|| {
        receivers
            .iter_mut()
            .map(|receiver| receiver.poll().codes[0])
            .min()
            == Some(0)
    });
    for receiver in &mut receivers {
        receiver.settle(&[0]);
    }
    // Even an otherwise matching retirement from another E rank is no fence.
    for info in &blocked_infos {
        senders[0]
            .shared
            .transport
            .sockets()
            .send(
                &info.endpoint,
                info.port,
                Reply::new(info, 1, None).to_frames(),
            )
            .unwrap();
    }
    // Missing ACKs outlive a cancel retry; no staged request drives this wait.
    thread::sleep(Duration::from_millis(1200));
    for (rank, receiver) in receivers.iter_mut().enumerate() {
        // The data plane copied out what this rank handed over.
        receiver.release_awaiting();
        assert_eq!(receiver.awaiting_release(), rank < fanout);
        // A rank whose write retired before the replica failed released its
        // slot; a blocked rank's lease still holds it.
        assert_eq!(
            receiver.pool_counts(),
            if rank < fanout { (0, 1) } else { (1, 0) }
        );
        receiver.stage("fresh", &[make_item(22)]);
    }
    for (rank, sender) in senders.iter_mut().enumerate() {
        assert!(sender.begin(22));
        sender.send(make_chunk(&sources[rank][BYTES..], 22));
    }
    for receiver in &mut receivers[..fanout] {
        assert_eq!(receiver.poll().codes, vec![1]);
    }
    assert!(senders[0].concluded().is_empty());
    libraries[0].release_writes();
    let mut landed: Vec<Vec<LandedItem>> = receivers.iter().map(|_| Vec::new()).collect();
    wait(|| {
        // Poll every rank each round: a rank that has not landed yet must
        // still ask, or the sender never completes the room's fanout.
        let mut done = true;
        for (receiver, sink) in receivers.iter_mut().zip(landed.iter_mut()) {
            let received = receiver.poll();
            sink.extend(received.landed.into_iter().flat_map(|batch| batch.items));
            done &= received.codes[0] == 2;
        }
        done
    });
    for (rank, receiver) in receivers.iter_mut().enumerate() {
        receiver.settle(&[2]);
        let part = &landed[rank][0];
        let (start, count) = if shard {
            crate::epd::shard_rows(rows, rank as i64, prefill_tp as i64)
        } else {
            (0, rows)
        };
        assert_eq!((part.row_start, part.row_count), (start, count));
        assert_eq!(part.slot, (count > 0).then_some(0));
        assert!(pools[rank][..count as usize]
            .iter()
            .all(|&byte| byte == 0x61 + (rank / fanout) as u8));
        assert!(pools[rank][count as usize..]
            .iter()
            .all(|&byte| byte == 0x5a));
        receiver.release_awaiting();
        assert!(!receiver.awaiting_release());
    }
    for sender in &mut senders {
        let mut concluded = sender.concluded();
        concluded.sort_unstable();
        assert_eq!(concluded, vec![20, 22]);
    }
}

#[test]
fn prefill_tp_full_copies_retire_before_reuse() {
    parallel_cancellation(1, 4, false, 7);
}

#[test]
fn encoder_and_prefill_tp_full_copies_retire_before_reuse() {
    parallel_cancellation(2, 4, false, 7);
}

#[test]
fn encoder_and_prefill_tp_row_shards_retire_before_reuse() {
    parallel_cancellation(2, 4, true, 7);
}

#[test]
fn empty_prefill_shards_join_parallel_retirement() {
    parallel_cancellation(2, 4, true, 3);
}

#[test]
fn pending_drop_fences_a_late_input_but_cannot_revoke_a_destination() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut encoder) = sender(&library, &source);
    let id = Bytes::from(encoder.shared.sender_id.clone());
    let drop = crate::epd::drop_pending_frames(&id, u64::MAX);
    encoder.shared.handle(&drop, &encoder.queues);
    assert!(!encoder.begin(u64::MAX));

    // Neither a retry directed to a previous process at this endpoint nor
    // a notification after publication may cancel this transfer.
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(5), 1);
    assert!(encoder.begin(1));
    let stale = crate::epd::drop_pending_frames(&Bytes::from_static(b"old"), 1);
    encoder.shared.handle(&stale, &encoder.queues);
    assert_eq!(encoder.readiness(1), Readiness::Waiting);
    prefill.stage("published", &[item(&server, 1)]);
    publish(&mut prefill, &encoder, 1);
    let late = crate::epd::drop_pending_frames(&id, 1);
    encoder.shared.handle(&late, &encoder.queues);
    assert_eq!(encoder.readiness(1), Readiness::Ready);
    encoder.send(chunk(&source, 1));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
}

#[test]
fn an_unpublished_input_is_cancelled_even_if_the_first_notice_is_lost() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut encoder) = sender(&library, &source);
    let (incoming, messages) = mpsc::channel();
    let remote = crate::Sockets::start("127.0.0.1", incoming).unwrap();
    http::put_json(
        &format!("http://127.0.0.1:{}/route", server.port()),
        &json!({"role": "Prefill", "world_size": 1, "dp_size": 1,
            "rank_ip": "127.0.0.1", "rank_port": remote.port(), "engine_rank": 0,
            "epd_sender_id": encoder.shared.sender_id}),
        Duration::from_secs(5),
    )
    .unwrap();
    let pool = vec![0; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(60), 1);
    assert!(encoder.begin(42));
    prefill.stage("unpublished", &[item(&server, 42)]);
    // Fail without polling or waiting for the connect thread.
    prefill.settle(&[0]);
    assert!(!prefill.awaiting_release());
    let notice = || loop {
        let frames = messages.recv_timeout(Duration::from_secs(5)).unwrap();
        if !is_registration(&frames) {
            break frames;
        }
    };
    let lost = notice();
    let retry = notice();
    assert_eq!(retry, lost);
    encoder.shared.handle(&retry, &encoder.queues);
    encoder.shared.handle(&retry, &encoder.queues);
    assert_eq!(encoder.readiness(42), Readiness::Cancelled);
    encoder.timed_out(42);
    assert_eq!(encoder.concluded(), [42]);
    assert!(!encoder.begin(42));
}

#[test]
fn lost_retirement_replies_keep_the_slot_until_a_retry_is_answered() {
    let library = NativeLibrary::new();
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    // A network peer deliberately withholds ACKs. No native writer exists,
    // so this peer can safely acknowledge any cancellation it receives.
    let (incoming, messages) = mpsc::channel();
    let remote = crate::Sockets::start("127.0.0.1", incoming).unwrap();
    http::put_json(
        &format!("http://127.0.0.1:{}/route", server.port()),
        &json!({"role": "Prefill", "world_size": 1, "dp_size": 1,
            "rank_ip": "127.0.0.1", "rank_port": remote.port(), "engine_rank": 0}),
        Duration::from_secs(5),
    )
    .unwrap();
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver(&library, &pool, Duration::from_secs(60), 1);
    // This sender advertised no pending-drop support. Only the published
    // lease should get cancellation frames, even with an unpublished sibling.
    let mut sibling = item(&server, 32);
    sibling.index = 1;
    prefill.stage("unacknowledged", &[item(&server, 30), sibling]);
    let mut published = None;
    wait(|| {
        prefill.poll();
        while let Ok(frames) = messages.try_recv() {
            if let Ok(info) = TransferInfo::from_frames(&frames) {
                published = Some(info);
            }
        }
        published.is_some()
    });
    let info = published.unwrap();
    prefill.settle(&[0]);
    // The request has left the staged list; background retries must continue.
    for _ in 0..3 {
        let frames = messages.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(TransferInfo::is_cancel(&frames));
        assert_eq!(TransferInfo::from_frames(&frames[1..]).unwrap(), info);
        prefill.release(&[]);
        assert_eq!(prefill.poll().codes, Vec::<i64>::new());
        assert!(prefill.awaiting_release());
    }
    prefill.stage("fresh", &[item(&server, 31)]);
    assert_eq!(prefill.poll().codes, vec![1]);
    let acknowledge = |info: &TransferInfo| {
        remote
            .send(
                &info.endpoint,
                info.port,
                Reply::new(info, 0, None).to_frames(),
            )
            .unwrap();
    };
    acknowledge(&info);
    let mut fresh = None;
    wait(|| {
        prefill.poll();
        while let Ok(frames) = messages.try_recv() {
            if let Ok(info) = TransferInfo::from_frames(&frames) {
                fresh = Some(info);
            }
        }
        fresh.is_some()
    });
    let fresh = fresh.unwrap();
    assert_eq!(fresh.room, 31);
    assert_eq!(fresh.embedding_ptr, info.embedding_ptr);
    assert!(fresh.generation > info.generation);
    assert!(pool.iter().all(|&byte| byte == 0x5a));
    prefill.settle(&[0]);
    acknowledge(&fresh);
    wait(|| {
        prefill.release(&[]);
        !prefill.awaiting_release()
    });
}

#[test]
fn prefill_tp_row_shards_retire_before_reuse() {
    parallel_cancellation(1, 4, true, 7);
}

#[test]
fn equal_encoder_and_prefill_tp_retire_before_reuse() {
    parallel_cancellation(2, 2, true, 7);
}

#[test]
fn empty_shard_without_ack_must_not_hold_memory_drain() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let mut encoder0 = Sender::start(SenderConfig {
        peer: peer(&library, vec![(source.as_ptr() as usize, source.len())]),
        bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
        tp_size: 2,
        bootstrap_timeout: Duration::from_secs(60),
        transfer_workers: 1,
    })
    .unwrap();
    // Encoder rank 1 loses contact: its network boundary never returns a
    // completion or cancellation reply, but records the actual control frames.
    let (incoming, messages) = mpsc::channel();
    let absent = crate::Sockets::start("127.0.0.1", incoming).unwrap();
    http::put_json(
        &format!("http://127.0.0.1:{}/route", server.port()),
        &json!({"role": "Prefill", "world_size": 2, "dp_size": 1,
            "rank_ip": "127.0.0.1", "rank_port": absent.port(), "engine_rank": 1}),
        Duration::from_secs(5),
    )
    .unwrap();
    let pool0 = vec![0x5a; BYTES];
    let pool1 = vec![0x5a; BYTES];
    let mut rank0 = receiver_rank(&library, &pool0, Duration::from_secs(60), 2, 0, true);
    let mut rank1 = receiver_rank(&library, &pool1, Duration::from_secs(60), 2, 1, true);
    let image = EmbeddingItem {
        rows: 1,
        ..item(&server, 60)
    };
    assert!(encoder0.begin(60));
    rank0.stage("one-row", std::slice::from_ref(&image));
    rank1.stage("one-row", &[image]);
    publish(&mut rank0, &encoder0, 60);
    let mut empty = None;
    wait(|| {
        rank1.poll();
        while let Ok(frames) = messages.try_recv() {
            if let Ok(info) = TransferInfo::from_frames(&frames) {
                empty = Some(info);
            }
        }
        empty.is_some()
    });
    let empty = empty.unwrap();
    assert_eq!((empty.row_start, empty.rows, empty.span), (1, 0, 1));
    encoder0.send(EmbeddingChunk {
        rows: 1,
        nbytes: 1,
        ..chunk(&source, 60)
    });
    wait(|| rank0.poll().codes == vec![2]);
    assert_eq!(pool0[0], source[0]);
    // Replica cancellation/failure settles both ranks even though rank 0's
    // native copy finished. Neither rank has a local embedding copy pending.
    rank0.settle(&[0]);
    rank1.settle(&[0]);
    // Rank 0's copy was handed over and copied out before the failure.
    rank0.release_awaiting();
    assert!(!rank0.awaiting_release());
    assert_eq!(rank0.pool_counts(), (1, 0));
    // Rank 1's empty shard never leased a slot.
    assert_eq!(rank1.pool_counts(), (1, 0));
    for _ in 0..2 {
        let frames = messages.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(TransferInfo::is_cancel(&frames));
        assert_eq!(TransferInfo::from_frames(&frames[1..]).unwrap(), empty);
        rank1.release(&[]);
        assert!(rank1.poll().codes.is_empty());
    }
    assert!(pool1.iter().all(|&byte| byte == 0x5a));
    assert!(
        !rank1.awaiting_release(),
        "a slotless lease blocked the memory-drain gate"
    );
}

#[test]
fn replayed_empty_shards_cannot_fail_the_next_room_generation() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let mut config = peer(&library, vec![(source.as_ptr() as usize, source.len())]);
    config.engine_rank = 1;
    let mut encoder = Sender::start(SenderConfig {
        peer: config,
        bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
        tp_size: 2,
        bootstrap_timeout: Duration::from_secs(60),
        transfer_workers: 1,
    })
    .unwrap();
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver_rank(&library, &pool, Duration::from_secs(60), 2, 1, true);
    let image = EmbeddingItem {
        rows: 1,
        ..item(&server, 61)
    };
    let payload = || EmbeddingChunk {
        rows: 1,
        nbytes: 1,
        ..chunk(&source, 61)
    };
    // A zero-row destination completes without ever entering the native write.
    library.block_writes();
    prefill.stage("old", std::slice::from_ref(&image));
    assert!(encoder.begin(61));
    let old = publish(&mut prefill, &encoder, 61);
    assert_eq!(old.rows, 0);
    encoder.send(payload());
    let landed = poll_until(&mut prefill, &[2]);
    prefill.settle(&[2]);
    assert_eq!(landed[0].slot, None);
    wait(|| encoder.shared.state().rooms[&61].concluded);
    assert_eq!(encoder.concluded(), vec![61]);
    assert!(!prefill.awaiting_release());
    // Replay before the fresh destination can establish the new generation.
    encoder.shared.handle(&old.to_frames(), &encoder.queues);
    prefill.stage("new", &[image]);
    assert!(encoder.begin(61));
    encoder.send(payload());
    let mut observed = 1;
    let mut landed = Vec::new();
    wait(|| {
        let received = prefill.poll();
        observed = received.codes[0];
        landed.extend(received.landed.into_iter().flat_map(|batch| batch.items));
        observed != 1
    });
    assert_eq!(
        observed, 2,
        "old empty destination poisoned the new room generation"
    );
    prefill.settle(&[2]);
    assert_eq!(landed[0].slot, None);
    wait(|| encoder.concluded() == vec![61]);
    assert!(!prefill.awaiting_release());
}

#[test]
fn empty_shard_retirement_does_not_fence_other_rooms_or_physical_slots() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let mut config = peer(&library, vec![(source.as_ptr() as usize, source.len())]);
    config.engine_rank = 1;
    let mut encoder = Sender::start(SenderConfig {
        peer: config,
        bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
        tp_size: 2,
        bootstrap_timeout: Duration::from_secs(60),
        transfer_workers: 1,
    })
    .unwrap();
    let pool = vec![0x5a; BYTES];
    let mut prefill = receiver_rank(&library, &pool, Duration::from_secs(60), 2, 1, true);
    let mut infos = Vec::new();
    for (rid, room, rows) in [
        ("nonempty", 62, 2),
        ("pending-empty", 63, 1),
        ("done-empty", 64, 1),
    ] {
        prefill.stage(
            rid,
            &[EmbeddingItem {
                rows,
                ..item(&server, room)
            }],
        );
        assert!(encoder.begin(room));
        infos.push(publish(&mut prefill, &encoder, room));
    }
    assert!(infos
        .iter()
        .all(|info| info.embedding_ptr == pool.as_ptr() as u64));
    assert_eq!(
        infos.iter().map(|info| info.rows).collect::<Vec<_>>(),
        [1, 0, 0]
    );
    encoder.send(EmbeddingChunk {
        rows: 1,
        nbytes: 1,
        ..chunk(&source, 64)
    });
    let landed = poll_until(&mut prefill, &[1, 1, 2]);
    prefill.settle(&[1, 1, 2]);
    assert_eq!(landed[0].slot, None);
    wait(|| encoder.concluded() == vec![64]);

    // A newer empty generation must not invalidate either older pending
    // destination: its placeholder aliases both, but owns neither one.
    for info in &infos[..2] {
        encoder.shared.handle(&info.to_frames(), &encoder.queues);
    }
    for (room, rows) in [(62, 2), (63, 1)] {
        encoder.send(EmbeddingChunk {
            rows,
            nbytes: rows as u64,
            ..chunk(&source, room)
        });
    }
    let mut landed = Vec::new();
    wait(|| {
        let received = prefill.poll();
        assert!(
            !received.codes.contains(&0),
            "unrelated retirement failed a pending lease: {:?}",
            received.codes
        );
        landed.extend(received.landed);
        received.codes == vec![2, 2]
    });
    prefill.settle(&[2, 2]);
    let slot_of = |rid: &str| {
        landed
            .iter()
            .find(|batch| batch.rid == rid)
            .and_then(|batch| batch.items.first())
            .map(|item| item.slot)
            .expect("the request landed")
    };
    assert_eq!(slot_of("nonempty"), Some(0));
    assert_eq!(slot_of("pending-empty"), None);
    assert_eq!(pool[0], source[1]);
    prefill.release_awaiting();
    assert!(!prefill.awaiting_release());
}

#[test]
fn sender_shutdown_finishes_the_current_write_and_drops_the_queue() {
    let library = NativeLibrary::new();
    let source = vec![0x41; BYTES];
    let (server, mut sender) = sender(&library, &source);
    let completion = sender.shutdown_completion().unwrap();
    let first_pool = vec![0; BYTES];
    let queued_pool = vec![0; BYTES];
    let mut first = receiver(&library, &first_pool, Duration::from_secs(60), 1);
    let mut queued = receiver(&library, &queued_pool, Duration::from_secs(60), 1);
    library.block_writes();
    first.stage("first", &[item(&server, 1)]);
    assert!(sender.begin(1));
    publish(&mut first, &sender, 1);
    sender.send(chunk(&source, 1));
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    queued.stage("queued", &[item(&server, 2)]);
    assert!(sender.begin(2));
    publish(&mut queued, &sender, 2);
    sender.send(chunk(&source, 2));
    assert!(sender.shared.state().rooms[&2].sending);
    drop(sender);
    library.release_writes();
    assert_eq!(
        completion.recv_timeout(Duration::from_secs(5)),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
    assert_eq!(first_pool, source);
    assert_eq!(queued_pool, vec![0; BYTES]);
}

#[test]
fn sender_shutdown_waits_for_native_destruction() {
    let library = NativeLibrary::new();
    let source = vec![1u8; BYTES];
    let (_server, sender) = sender(&library, &source);
    let completion = sender.shutdown_completion().unwrap();
    library.block_destroy();
    drop(sender);
    let entered = library.wait_destroy_entered(Duration::from_secs(3));
    let waiting = completion.recv_timeout(Duration::from_millis(50));
    library.release_destroy();
    let finished = completion.recv_timeout(Duration::from_secs(3));
    assert!(entered);
    assert_eq!(waiting, Err(std::sync::mpsc::RecvTimeoutError::Timeout));
    assert_eq!(
        finished,
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
}

#[test]
fn receiver_shutdown_skips_queued_bootstrap_lookups() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let library = NativeLibrary::new();
    let pool = vec![0u8; BYTES];
    let mut receiver = receiver(&library, &pool, Duration::from_secs(60), 1);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (release, released) = std::sync::mpsc::channel();
    let (entered, started) = std::sync::mpsc::channel();
    let server = {
        let requests = requests.clone();
        let stop = stop.clone();
        thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let (mut stream, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(error) => panic!("test HTTP accept failed: {error}"),
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                let mut bytes = [0u8; 4096];
                let _ = stream.read(&mut bytes);
                if requests.fetch_add(1, Ordering::AcqRel) == 0 {
                    entered.send(()).unwrap();
                    released.recv_timeout(Duration::from_secs(3)).unwrap();
                }
                let _ = stream.write_all(
                    b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        })
    };
    let items: Vec<_> = (0..32)
        .map(|room| EmbeddingItem {
            index: room as usize,
            host: "127.0.0.1".into(),
            port,
            room,
            rows: 1,
        })
        .collect();
    receiver.stage("queued", &items);
    started.recv_timeout(Duration::from_secs(3)).unwrap();
    let completion = receiver.shutdown_completion().unwrap();
    drop(receiver);
    release.send(()).unwrap();
    let finished = completion.recv_timeout(Duration::from_secs(3));
    stop.store(true, Ordering::Release);
    server.join().unwrap();
    assert_eq!(
        finished,
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
    assert_eq!(
        requests.load(Ordering::Acquire),
        1,
        "shutdown drained the lookup backlog"
    );
}
