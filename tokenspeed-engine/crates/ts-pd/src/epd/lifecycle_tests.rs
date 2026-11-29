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
    control::{EmbeddingItem, EmbeddingReceiver},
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
    Receiver::start_standalone(
        ReceiverConfig {
            tp_size,
            tp_rank: 0,
            hidden: 1,
            num_deepstack: 0,
            dtype: "torch.uint8".to_owned(),
            element_size: 1,
            shard: false,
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

fn land(receiver: &mut Receiver) {
    wait(|| receiver.poll() == vec![2]);
    let landed = receiver.settle(&[2]);
    assert_eq!(landed.len(), 1);
    assert_eq!(landed[0].items[0].slot, Some(0));
}

fn fail_receive(receiver: &mut Receiver) {
    wait(|| receiver.poll() == vec![0]);
    assert!(receiver.settle(&[0]).is_empty());
}

#[test]
fn queued_write_cannot_overwrite_a_slot_after_the_old_quarantine() {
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
    // The worker is still held on room 1; A is queued behind it.
    thread::sleep(Duration::from_secs(11));
    assert!(prefill.awaiting_release());
    prefill.stage("B", &[item(&server, 3)]);
    assert!(sender.begin(3));
    sender.send(chunk(&source[BYTES..], 3));
    assert_eq!(prefill.poll(), vec![1]);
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
    wait(|| sender.shared.state().rooms[&10].uncertain);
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
    assert_eq!(prefill.poll(), vec![1, 0, 0]);
    assert!(prefill.settle(&[1, 0, 0]).is_empty());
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
    let _ = sender.shared.transport.sockets.send(
        &new.endpoint,
        new.port,
        Reply::new(&new, 99, Some(TransferPoll::Success)).to_frames(),
    );
    thread::sleep(Duration::from_millis(100));
    assert_eq!(prefill.poll(), vec![1]);
    sender.send(chunk(&source, 13));
    land(&mut prefill);
    assert_eq!(pool, source);
    prefill.release(&[0]);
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
