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

//! An encode rank's sender and prefill ranks' receivers in one process,
//! rendezvousing through a bootstrap server, the rows crossing over RDMA.
//!
//! Needs an RDMA device and `TS_MOONCAKE_LIBRARY` naming
//! `libtokenspeed_transfer_engine.so`; without the variable the tests return
//! at once. The send slot and the receive pools are host buffers.

use std::{
    path::PathBuf,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::{
    receiver::{PoolRegion, Receiver, ReceiverConfig},
    sender::{Sender, SenderConfig},
    shard_rows,
};
use crate::{
    bootstrap::{BootstrapServer, Registry},
    control::{
        EmbeddingChunk, EmbeddingItem, EmbeddingReceiver, EmbeddingSender, LandedItems, Readiness,
    },
    PeerConfig, Transport,
};

const HIDDEN: i64 = 8;
const ELEMENT: i64 = 4;
const SLOT_BYTES: usize = 4096;

fn library() -> Option<PathBuf> {
    std::env::var_os("TS_MOONCAKE_LIBRARY").map(PathBuf::from)
}

fn peer(library: PathBuf, regions: Vec<(usize, usize)>, engine_rank: i64) -> PeerConfig {
    PeerConfig {
        library,
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank,
        memory_owner: None,
        metrics: None,
    }
}

struct Node {
    server: BootstrapServer,
    sender: Sender,
    /// The send slot the rows are read from.
    ring: Vec<u8>,
}

fn encode_node(library: PathBuf, bootstrap_timeout: Duration) -> Node {
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let ring: Vec<u8> = (0..SLOT_BYTES).map(|i| (i % 251) as u8 + 1).collect();
    let sender = Sender::start(SenderConfig {
        peer: peer(library, vec![(ring.as_ptr() as usize, ring.len())], 0),
        bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
        tp_size: 1,
        bootstrap_timeout,
        transfer_workers: 2,
    })
    .unwrap();
    Node {
        server,
        sender,
        ring,
    }
}

/// A prefill rank's receiver over its own transfer engine, with `slots`
/// equal slots of its pool.
fn receiver(
    library: PathBuf,
    pool: &[u8],
    slots: usize,
    tp_size: i64,
    tp_rank: i64,
    shard: bool,
) -> Receiver {
    receiver_timeout(
        library,
        pool,
        slots,
        tp_size,
        tp_rank,
        shard,
        Duration::from_secs(30),
    )
}

/// A prefill rank's receiver that times out after `timeout`.
fn receiver_timeout(
    library: PathBuf,
    pool: &[u8],
    slots: usize,
    tp_size: i64,
    tp_rank: i64,
    shard: bool,
    timeout: Duration,
) -> Receiver {
    let (incoming, _messages) = mpsc::channel();
    let transport: Arc<Transport> =
        Transport::start(&peer(library, Vec::new(), 10 + tp_rank), incoming).unwrap();
    Receiver::start(
        ReceiverConfig {
            tp_size,
            tp_rank,
            hidden: HIDDEN,
            num_deepstack: 0,
            dtype: "torch.float32".to_owned(),
            element_size: ELEMENT,
            shard,
            pool: Some(PoolRegion {
                base: pool.as_ptr() as u64,
                slot_bytes: (pool.len() / slots) as u64,
                slots,
            }),
            deepstack_pool: None,
            timeout,
        },
        transport,
    )
    .unwrap()
}

fn item(port: u16, room: u64, rows: i64) -> EmbeddingItem {
    EmbeddingItem {
        index: 0,
        host: "127.0.0.1".to_owned(),
        port,
        room,
        rows,
    }
}

fn chunk(ring: &[u8], room: u64, rows: i64) -> EmbeddingChunk {
    EmbeddingChunk {
        room,
        source: ring.as_ptr() as u64,
        rows,
        hidden: HIDDEN,
        dtype: "torch.float32".to_owned(),
        nbytes: (rows * HIDDEN * ELEMENT) as u64,
        deepstack_source: 0,
        deepstack_width: 0,
        deepstack_nbytes: 0,
        rvq_bytes: None,
    }
}

/// Poll `receivers` (each pre-allocates only when polled) until each one's
/// staged request settles; their codes and the items they handed over.
fn settle_all(receivers: &mut [Receiver]) -> Vec<(i64, Vec<LandedItems>)> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut handed: Vec<Vec<LandedItems>> = vec![Vec::new(); receivers.len()];
    let mut settled: Vec<Option<i64>> = vec![None; receivers.len()];
    while settled.iter().any(Option::is_none) {
        for ((receiver, outcome), handed) in receivers.iter_mut().zip(&mut settled).zip(&mut handed)
        {
            if outcome.is_some() {
                continue;
            }
            let received = receiver.poll();
            handed.extend(received.landed);
            let code = received.codes[0];
            if code != 1 {
                receiver.settle(&received.codes);
                *outcome = Some(code);
            }
        }
        assert!(Instant::now() < deadline, "a receive never settled");
        thread::sleep(Duration::from_millis(5));
    }
    settled
        .into_iter()
        .zip(handed)
        .map(|(code, landed)| (code.unwrap(), landed))
        .collect()
}

fn settle(receiver: &mut Receiver) -> (i64, Vec<LandedItems>) {
    settle_all(std::slice::from_mut(receiver)).pop().unwrap()
}

/// Like `settle_all`, but releases each handed slot as the data plane would,
/// so a request with more items than slots recycles them; the ranks poll
/// together, as one rank's item waits for the others' asks.
fn settle_all_releasing(receivers: &mut [Receiver]) -> Vec<(i64, Vec<LandedItems>)> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut handed: Vec<Vec<LandedItems>> = vec![Vec::new(); receivers.len()];
    let mut settled: Vec<Option<i64>> = vec![None; receivers.len()];
    while settled.iter().any(Option::is_none) {
        for ((receiver, outcome), handed) in receivers.iter_mut().zip(&mut settled).zip(&mut handed)
        {
            if outcome.is_some() {
                continue;
            }
            let received = receiver.poll();
            let slots: Vec<usize> = received
                .landed
                .iter()
                .flat_map(|batch| batch.items.iter().filter_map(|item| item.slot))
                .collect();
            handed.extend(received.landed);
            receiver.release(&slots);
            let code = received.codes[0];
            if code != 1 {
                receiver.settle(&received.codes);
                *outcome = Some(code);
            }
        }
        assert!(Instant::now() < deadline, "a receive never settled");
        thread::sleep(Duration::from_millis(5));
    }
    settled
        .into_iter()
        .zip(handed)
        .map(|(code, landed)| (code.unwrap(), landed))
        .collect()
}

fn concluded(sender: &mut Sender, room: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !sender.concluded().contains(&room) {
        assert!(Instant::now() < deadline, "room {room} never concluded");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn an_item_reaches_its_prefill_rank() {
    let Some(library) = library() else {
        eprintln!("TS_MOONCAKE_LIBRARY is not set; skipping");
        return;
    };
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 1, 1, 0, false);
    let rows = 5;
    // The receiver may ask before the encode request arrives, or after.
    prefill.stage("r1", &[item(node.server.port(), 42, rows)]);
    assert!(node.sender.begin(42));
    // Another request cannot take the room.
    assert!(!node.sender.begin(42));
    node.sender.send(chunk(&node.ring, 42, rows));

    let (code, landed) = settle(&mut prefill);
    assert_eq!(code, 2);
    let item = &landed[0].items[0];
    assert_eq!(
        (item.slot, item.row_start, item.row_count),
        (Some(0), 0, rows)
    );
    let bytes = (rows * HIDDEN * ELEMENT) as usize;
    assert_eq!(pool[..bytes], node.ring[..bytes]);
    assert!(pool[bytes..].iter().all(|&byte| byte == 0));
    concluded(&mut node.sender, 42);
    // The data plane copied the rows out: the slot takes the next item.
    assert!(prefill.awaiting_release());
    prefill.release(&[0]);
    assert!(!prefill.awaiting_release());
}

#[test]
fn sharded_prefill_ranks_each_receive_their_rows() {
    let Some(library) = library() else {
        eprintln!("TS_MOONCAKE_LIBRARY is not set; skipping");
        return;
    };
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pools = [vec![0u8; SLOT_BYTES], vec![0u8; SLOT_BYTES]];
    // One encode rank serves both: it writes once both asked.
    let mut ranks: Vec<Receiver> = (0..2)
        .map(|rank| receiver(library.clone(), &pools[rank], 1, 2, rank as i64, true))
        .collect();
    let rows = 7;
    assert!(node.sender.begin(9));
    node.sender.send(chunk(&node.ring, 9, rows));
    for rank in &mut ranks {
        rank.stage("r1", &[item(node.server.port(), 9, rows)]);
    }
    let row_bytes = (HIDDEN * ELEMENT) as usize;
    for (rank, (code, landed)) in settle_all(&mut ranks).into_iter().enumerate() {
        assert_eq!(code, 2);
        let (start, count) = shard_rows(rows, rank as i64, 2);
        let item = &landed[0].items[0];
        assert_eq!((item.row_start, item.row_count), (start, count));
        // The shard lands packed at the slot's start.
        let (start, count) = (start as usize * row_bytes, count as usize * row_bytes);
        assert_eq!(pools[rank][..count], node.ring[start..start + count]);
    }
    concluded(&mut node.sender, 9);
}

/// An empty shard hands its room over without leasing a slot. A later request
/// naming that room must still be refused, as the ranks that leased a slot
/// do, until the first request settles.
#[test]
fn an_empty_shard_refuses_its_handed_room() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pools = [
        vec![0u8; SLOT_BYTES],
        vec![0u8; SLOT_BYTES],
        vec![0u8; SLOT_BYTES],
        vec![0u8; SLOT_BYTES],
    ];
    // Two rows over four ranks: ranks 2 and 3 receive an empty shard.
    let mut ranks: Vec<Receiver> = (0..4)
        .map(|rank| receiver(library.clone(), &pools[rank], 1, 4, rank as i64, true))
        .collect();
    let (rows, room) = (2, 13);
    assert!(node.sender.begin(room));
    node.sender.send(chunk(&node.ring, room, rows));
    for rank in &mut ranks {
        rank.stage("r1", &[item(node.server.port(), room, rows)]);
    }
    // Poll until every rank handed its item over, without settling.
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut codes = vec![1i64; 4];
    while codes.iter().any(|&code| code != 2) {
        for (rank, code) in ranks.iter_mut().zip(&mut codes) {
            *code = rank.poll().codes[0];
        }
        assert!(Instant::now() < deadline, "the items never landed");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        ranks[2].pool_counts(),
        (1, 0),
        "an empty shard leased a slot"
    );
    // A later request naming the handed room is refused on every rank,
    // including the empty shards.
    for rank in &mut ranks {
        rank.stage("r2", &[item(node.server.port(), room, rows)]);
    }
    for rank in &mut ranks {
        let received = rank.poll();
        assert_eq!(received.codes, [2, 0]);
        assert!(
            received.failures[1]
                .as_deref()
                .is_some_and(|reason| reason.contains("duplicate EPD room")),
            "an empty shard accepted a handed room: {:?}",
            received.failures[1]
        );
    }
    for rank in &mut ranks {
        rank.settle(&[2, 0]);
    }
}

#[test]
fn a_failed_room_fails_its_prefill_ranks() {
    let Some(library) = library() else {
        eprintln!("TS_MOONCAKE_LIBRARY is not set; skipping");
        return;
    };
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library.clone(), &pool, 1, 1, 0, false);
    assert!(node.sender.begin(5));
    prefill.stage("r1", &[item(node.server.port(), 5, 3)]);
    // Wait until the rank asked, then say the vision tower failed on it.
    let deadline = Instant::now() + Duration::from_secs(10);
    while node.sender.asks(5) == 0 {
        assert_eq!(prefill.poll().codes, vec![1]);
        assert!(
            Instant::now() < deadline,
            "the ask never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    node.sender.fail(5, "the vision tower failed");
    assert_eq!(settle(&mut prefill).0, 0);
    concluded(&mut node.sender, 5);
    // A prefill rank that asks only now learns it at once.
    let mut late = receiver(library, &pool, 1, 1, 0, false);
    late.stage("r1", &[item(node.server.port(), 5, 3)]);
    assert_eq!(settle(&mut late).0, 0);
}

#[test]
fn an_item_whose_fanout_never_completes_fails() {
    let Some(library) = library() else {
        eprintln!("TS_MOONCAKE_LIBRARY is not set; skipping");
        return;
    };
    let mut node = encode_node(library.clone(), Duration::from_secs(1));
    let pool = vec![0u8; SLOT_BYTES];
    // Rank 0 of a two-rank prefill node asks; rank 1 never does.
    let mut prefill = receiver(library, &pool, 1, 2, 0, true);
    assert!(node.sender.begin(11));
    prefill.stage("r1", &[item(node.server.port(), 11, 4)]);
    node.sender.send(chunk(&node.ring, 11, 4));
    assert_eq!(settle(&mut prefill).0, 0);
    concluded(&mut node.sender, 11);
}

/// A request may carry more items than the pool has slots: a slot returns as
/// soon as the data plane copied its item out, and the next item leases it.
/// The fixture's CPU library stands in for the transfer engine, so this needs
/// no RDMA device.
#[test]
fn a_request_with_more_items_than_slots_progresses() {
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    // One slot for a request of two items.
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 1, 1, 0, false);
    let (first_room, second_room) = (21, 22);
    assert!(node.sender.begin(first_room));
    assert!(node.sender.begin(second_room));
    node.sender.send(chunk(&node.ring, first_room, 3));
    node.sender.send(chunk(&node.ring, second_room, 5));
    prefill.stage(
        "r1",
        &[
            item(node.server.port(), first_room, 3),
            EmbeddingItem {
                index: 1,
                ..item(node.server.port(), second_room, 5)
            },
        ],
    );

    // The first item lands and is handed over while the request still waits
    // for the second, which has no slot yet.
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut handed = Vec::new();
    while handed.is_empty() {
        let received = prefill.poll();
        assert_eq!(received.codes[0], 1, "the request cannot be landed yet");
        handed.extend(received.landed);
        assert!(Instant::now() < deadline, "the first item never landed");
        thread::sleep(Duration::from_millis(5));
    }
    let indices: Vec<usize> = handed
        .iter()
        .flat_map(|batch| &batch.items)
        .map(|item| item.index)
        .collect();
    assert_eq!(indices, [0]);
    let slot = handed[0].items[0].slot.expect("the first item's slot");
    assert!(prefill.awaiting_release());
    assert!(prefill.copies_pending());

    // The data plane copied it out: its slot takes the second item.
    prefill.release(&[slot]);
    assert!(!prefill.copies_pending());
    loop {
        let received = prefill.poll();
        handed.extend(received.landed);
        if received.codes[0] != 1 {
            prefill.settle(&received.codes);
            assert_eq!(received.codes[0], 2, "the request landed");
            break;
        }
        assert!(Instant::now() < deadline, "the second item never landed");
        thread::sleep(Duration::from_millis(5));
    }
    let indices: Vec<usize> = handed
        .iter()
        .flat_map(|batch| &batch.items)
        .map(|item| item.index)
        .collect();
    assert_eq!(indices, [0, 1]);
    // Both rooms concluded; `concluded` drains, so ask for them together.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut done = node.sender.concluded();
    while !(done.contains(&first_room) && done.contains(&second_room)) {
        assert!(Instant::now() < deadline, "a room never concluded");
        thread::sleep(Duration::from_millis(5));
        done.extend(node.sender.concluded());
    }
}

/// The expiry runs from the admission even when the prefill rank asked
/// before the encode side admitted the request: the ask's arrival must not
/// spend the item's rendezvous budget.
#[test]
fn the_expiry_is_anchored_at_admission_when_the_ask_came_first() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_millis(2000));
    let pool = vec![0u8; SLOT_BYTES];
    // Rank 0 of a two-rank prefill block: rank 1 never asks, so the room
    // stays incomplete and can expire.
    let mut prefill = receiver(library, &pool, 1, 2, 0, true);
    let room = 97;
    prefill.stage("r1", &[item(node.server.port(), room, 4)]);
    let deadline = Instant::now() + Duration::from_secs(10);
    while node.sender.asks(room) == 0 {
        prefill.poll();
        assert!(
            Instant::now() < deadline,
            "the ask never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    // The ask is a second old when the admission arrives: still inside the
    // un-begun bound, but half of the room's budget spent.
    thread::sleep(Duration::from_millis(1000));
    assert!(node.sender.begin(room));
    // The clock starts here, not at the ask: 1.1 s later the room is still
    // waiting, though a clock anchored at the ask would have expired it.
    thread::sleep(Duration::from_millis(1100));
    assert_ne!(node.sender.readiness(room), Readiness::Expired);
    while node.sender.readiness(room) != Readiness::Expired {
        assert!(Instant::now() < deadline, "the room never expired");
        thread::sleep(Duration::from_millis(5));
    }
}

/// The encode-side expiry is anchored at admission: an item whose turn in the
/// receive pool comes after the bootstrap timeout expires while its prefill
/// rank is still within its own, longer waiting timeout. Raising the waiting
/// timeout alone does not widen this bound.
#[test]
fn an_item_that_waits_for_the_pool_past_the_bootstrap_timeout_expires() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_millis(500));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver_timeout(library, &pool, 1, 1, 0, false, Duration::from_secs(5));
    let (first, second) = (91, 92);
    assert!(node.sender.begin(first));
    assert!(node.sender.begin(second));
    node.sender.send(chunk(&node.ring, first, 3));
    prefill.stage(
        "r1",
        &[
            item(node.server.port(), first, 3),
            EmbeddingItem {
                index: 1,
                ..item(node.server.port(), second, 3)
            },
        ],
    );
    // The first item takes the only slot; the second cannot ask yet.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut first_landed = false;
    while !first_landed {
        let received = prefill.poll();
        first_landed = received.landed.iter().any(|batch| !batch.items.is_empty());
        assert!(Instant::now() < deadline, "the first item never landed");
        thread::sleep(Duration::from_millis(5));
    }
    // The slot stays leased, so the second item's ask never comes: its room
    // expires from admission, not from a first ask.
    while node.sender.readiness(second) != Readiness::Expired {
        assert!(Instant::now() < deadline, "the unasked room never expired");
        thread::sleep(Duration::from_millis(5));
    }
    // The prefill request's own wait is longer and is still running.
    assert_eq!(prefill.poll().codes[0], 1);
}

/// A concluded room leaves the sender's state: a queued duplicate for it must
/// be dropped, which the loop learns from `Readiness::Concluded`.
#[test]
fn a_concluded_room_reports_concluded() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 1, 1, 0, false);
    let room = 101;
    assert!(node.sender.begin(room));
    node.sender.send(chunk(&node.ring, room, 3));
    prefill.stage("r1", &[item(node.server.port(), room, 3)]);
    assert_eq!(settle(&mut prefill).0, 2);
    // `concluded` drains the room; the sender no longer tracks it.
    concluded(&mut node.sender, room);
    assert_eq!(node.sender.readiness(room), Readiness::Concluded);
}

/// An item is handed over only once every prefill rank has asked for its
/// destination: until then its rows stay out of the send slot, and a room the
/// prefill ranks never asked for expires from readiness without encoding or
/// taking a slot.
#[test]
fn a_send_waits_for_its_prefill_destinations() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library.clone(), &pool, 1, 1, 0, false);
    let room = 51;
    assert!(node.sender.begin(room));
    // No prefill rank has asked yet.
    assert_eq!(node.sender.readiness(room), Readiness::Waiting);
    prefill.stage("r1", &[item(node.server.port(), room, 3)]);
    let deadline = Instant::now() + Duration::from_secs(30);
    while node.sender.readiness(room) != Readiness::Ready {
        prefill.poll();
        assert!(Instant::now() < deadline, "the prefill rank never asked");
        thread::sleep(Duration::from_millis(5));
    }
    // Handed over, its rows land at once instead of parking.
    node.sender.send(chunk(&node.ring, room, 3));
    let mut landed = 0;
    while landed == 0 {
        let received = prefill.poll();
        landed += received.landed.len();
        assert!(Instant::now() < deadline, "the item never landed");
        thread::sleep(Duration::from_millis(5));
    }
    // A room nobody asks for expires: the loop fails it instead of handing
    // it over.
    let mut orphan = encode_node(library, Duration::from_millis(50));
    assert!(orphan.sender.begin(room + 1));
    while orphan.sender.readiness(room + 1) != Readiness::Expired {
        assert!(
            Instant::now() < deadline,
            "the orphan room never went stale"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

/// A stale room fails at the deadline it already passed, not after a second
/// bootstrap timeout.
#[test]
fn a_stale_room_fails_at_its_own_deadline() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library, Duration::from_secs(1));
    assert!(node.sender.begin(71));
    while node.sender.readiness(71) != Readiness::Expired {
        thread::sleep(Duration::from_millis(5));
    }
    node.sender.send(chunk(&node.ring, 71, 3));
    let deadline = Instant::now() + Duration::from_millis(500);
    let mut done = node.sender.concluded();
    while !done.contains(&71) {
        assert!(
            Instant::now() < deadline,
            "the stale room waited a second bootstrap timeout"
        );
        thread::sleep(Duration::from_millis(5));
        done.extend(node.sender.concluded());
    }
}

/// A failure after some items were handed over: the handed items' slots come
/// back through `release`, and a failed item's slot whose room already
/// concluded returns at once, so the pool never loses or duplicates a slot.
#[test]
fn a_failure_after_partial_hand_over_returns_each_slot_once() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    // Two items, two slots: the first lands and is handed over, the second's
    // room fails.
    let pool = vec![0u8; 2 * SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 2, 1, 0, false);
    let (first_room, second_room) = (61, 62);
    assert!(node.sender.begin(first_room));
    assert!(node.sender.begin(second_room));
    node.sender.send(chunk(&node.ring, first_room, 3));
    prefill.stage(
        "r1",
        &[
            item(node.server.port(), first_room, 3),
            EmbeddingItem {
                index: 1,
                ..item(node.server.port(), second_room, 4)
            },
        ],
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    let handed = loop {
        let received = prefill.poll();
        assert_eq!(received.codes[0], 1, "the request cannot be landed yet");
        if !received.landed.is_empty() {
            break received.landed;
        }
        assert!(Instant::now() < deadline, "the first item never landed");
        thread::sleep(Duration::from_millis(5));
    };
    // Fail the second item's room once its ask reached the sender.
    while node.sender.asks(second_room) == 0 {
        assert_eq!(prefill.poll().codes[0], 1);
        assert!(Instant::now() < deadline, "the second item never asked");
        thread::sleep(Duration::from_millis(5));
    }
    node.sender.fail(second_room, "the vision tower failed");
    let received = loop {
        let received = prefill.poll();
        if received.codes[0] == 0 {
            break received;
        }
        assert!(
            Instant::now() < deadline,
            "the failed room never failed its request"
        );
        thread::sleep(Duration::from_millis(5));
    };
    prefill.settle(&received.codes);
    // The handed item's slot waits for its copy out; the failed item's lease
    // waits for the encode rank to retire a write it may have started, even
    // though its status was a failure. A retirement acknowledged before
    // `settle` reclaims legitimately returns the failed slot early, so only
    // "one slot is still owed" is fixed here.
    assert!(
        matches!(prefill.pool_counts(), (0, 1) | (1, 0)),
        "slot ownership lost or duplicated: {:?}",
        prefill.pool_counts()
    );
    let slot = handed[0].items[0].slot.expect("the first item's slot");
    prefill.release(&[slot]);
    // The handed slot is back; the failed one is either still owed or the
    // acknowledgement above already returned it.
    assert!(
        matches!(prefill.pool_counts(), (1, 1) | (2, 0)),
        "slot ownership lost or duplicated: {:?}",
        prefill.pool_counts()
    );
    // The encode rank acknowledges the cancelled lease, freeing its slot.
    while prefill.pool_counts() != (2, 0) {
        prefill.release(&[]);
        assert!(
            Instant::now() < deadline,
            "the failed item's slot never retired"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!prefill.awaiting_release());

    // Both slots are back (the concluded room's and the hand-over's), so a
    // new request takes one.
    let third_room = 63;
    assert!(node.sender.begin(third_room));
    node.sender.send(chunk(&node.ring, third_room, 2));
    prefill.stage("r2", &[item(node.server.port(), third_room, 2)]);
    let (code, landed) = settle(&mut prefill);
    assert_eq!(code, 2);
    assert!(landed[0].items[0].slot.is_some());
    concluded(&mut node.sender, third_room);
}

/// Row sharding with more items than slots: both ranks receive each item's
/// shard in turn, the handed slot returning before the next item leases it.
#[test]
fn sharded_ranks_recycle_their_slot_across_a_requests_items() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pools = [vec![0u8; SLOT_BYTES], vec![0u8; SLOT_BYTES]];
    // One encode rank serves both, one slot per rank.
    let mut ranks: Vec<Receiver> = (0..2)
        .map(|rank| receiver(library.clone(), &pools[rank], 1, 2, rank as i64, true))
        .collect();
    let (first_room, second_room) = (51, 52);
    assert!(node.sender.begin(first_room));
    assert!(node.sender.begin(second_room));
    node.sender.send(chunk(&node.ring, first_room, 5));
    node.sender.send(chunk(&node.ring, second_room, 7));
    for rank in &mut ranks {
        rank.stage(
            "r1",
            &[
                item(node.server.port(), first_room, 5),
                EmbeddingItem {
                    index: 1,
                    ..item(node.server.port(), second_room, 7)
                },
            ],
        );
    }
    let outcomes = settle_all_releasing(&mut ranks);
    for (rank, (code, handed)) in outcomes.iter().enumerate() {
        assert_eq!(*code, 2);
        let items: Vec<_> = handed.iter().flat_map(|batch| &batch.items).collect();
        assert_eq!(
            items.iter().map(|item| item.index).collect::<Vec<_>>(),
            [0, 1]
        );
        for (item, rows) in items.iter().zip([5, 7]) {
            let (start, count) = shard_rows(rows, rank as i64, 2);
            assert_eq!((item.row_start, item.row_count), (start, count));
        }
        // The two items took the one slot in turn.
        assert!(items[0].slot.is_some());
        assert_eq!(items[0].slot, items[1].slot);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut done = node.sender.concluded();
    while !(done.contains(&first_room) && done.contains(&second_room)) {
        assert!(Instant::now() < deadline, "a room never concluded");
        thread::sleep(Duration::from_millis(5));
        done.extend(node.sender.concluded());
    }
}

/// A cancellation of a transfer the encode rank parked: the receiver holds
/// the slot until that room concludes (the encode rank may still write), the
/// cancel frees the send slot at once instead of parking it until the
/// bootstrap timeout, and the retirement ack for the cancelled lease
/// releases the held slot.
#[test]
fn a_cancelled_parked_transfer_frees_its_slot_when_the_room_concludes() {
    // The fixture's CPU library stands in for the transfer engine.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    // Rank 0 of a two-rank sharded block: rank 1 never asks, so the chunk
    // stays parked at the encode rank.
    let mut prefill = receiver(library, &pool, 1, 2, 0, true);
    let room = 71;
    assert!(node.sender.begin(room));
    node.sender.send(chunk(&node.ring, room, 4));
    prefill.stage("r1", &[item(node.server.port(), room, 4)]);
    // Poll until this rank's ask reached the encode rank: the chunk stays
    // parked there because rank 1 never asks.
    let deadline = Instant::now() + Duration::from_secs(10);
    while node.sender.asks(room) == 0 {
        assert_eq!(prefill.poll().codes[0], 1);
        assert!(
            Instant::now() < deadline,
            "the ask never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(prefill.pool_counts(), (0, 0), "the item leased its slot");

    // The request fails elsewhere (its replica rank timed out): the receiver
    // gives the room up but may not reuse the slot until it concludes.
    prefill.settle(&[0]);
    // The lease is owed or its acknowledgement already returned it.
    assert!(
        matches!(prefill.pool_counts(), (0, 1) | (1, 0)),
        "slot ownership lost or duplicated: {:?}",
        prefill.pool_counts()
    );

    // The cancel reaches the encode rank: the parked chunk is dropped and
    // its send slot returns without waiting for the bootstrap timeout.
    let mut done = node.sender.concluded();
    while !done.contains(&room) {
        assert!(
            Instant::now() < deadline,
            "the cancelled room never concluded"
        );
        thread::sleep(Duration::from_millis(5));
        done.extend(node.sender.concluded());
    }
    // The cancelled room stays unwritable after the loop reclaimed its
    // state: a queued admission for it is dropped, never handed over.
    assert_eq!(node.sender.readiness(room), Readiness::Cancelled);
    // The encode rank's retirement ack for the cancelled lease releases the
    // held slot; its failure status alone would not.
    while prefill.pool_counts() != (1, 0) {
        prefill.release(&[]);
        assert!(
            Instant::now() < deadline,
            "the held slot never returned after the room concluded"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!prefill.awaiting_release());
}

/// A cancelled room whose admission the loop drops must conclude: its cancel
/// could not conclude it while the admission still held it, and nothing else
/// will send or time it out now that the admission is gone.
#[test]
fn a_dropped_cancelled_room_concludes() {
    // The fixture's CPU library stands in for the transfer engine, so this
    // needs no RDMA device.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 1, 1, 0, false);
    let room = 83;
    assert!(node.sender.begin(room));
    prefill.stage("r1", &[item(node.server.port(), room, 3)]);
    // Wait until this rank asked; the room is ready but never handed over.
    let deadline = Instant::now() + Duration::from_secs(10);
    while node.sender.asks(room) == 0 {
        prefill.poll();
        assert!(
            Instant::now() < deadline,
            "the ask never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(node.sender.readiness(room), Readiness::Ready);
    // The request fails elsewhere: the prefill rank cancels its lease while
    // the admission is still queued.
    prefill.settle(&[0]);
    while node.sender.readiness(room) != Readiness::Cancelled {
        assert!(
            Instant::now() < deadline,
            "the cancel never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    // The loop drops the admission and tells the sender.
    node.sender.timed_out(room);
    let done = node.sender.concluded();
    assert!(
        done.contains(&room),
        "a cancelled queued room was never concluded"
    );
}

/// Two failed requests whose rooms share one encode rank each cancel: the
/// first one's eviction must not drop the second's cancellation.
#[test]
fn failed_requests_sharing_an_encode_rank_both_cancel() {
    // The fixture's CPU library stands in for the transfer engine.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; 2 * SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 2, 2, 0, true);
    let (first, second) = (91, 92);
    for room in [first, second] {
        assert!(node.sender.begin(room));
        node.sender.send(chunk(&node.ring, room, 4));
    }
    prefill.stage("r1", &[item(node.server.port(), first, 4)]);
    prefill.stage("r2", &[item(node.server.port(), second, 4)]);
    let deadline = Instant::now() + Duration::from_secs(10);
    while node.sender.asks(first) == 0 || node.sender.asks(second) == 0 {
        prefill.poll();
        assert!(
            Instant::now() < deadline,
            "the asks never reached the sender"
        );
        thread::sleep(Duration::from_millis(5));
    }
    prefill.settle(&[0, 0]);
    // Both published leases wait for the encode rank to retire their
    // writes, and the cancellation reached it for both rooms. An
    // acknowledgement processed before `settle` reclaims legitimately
    // returns its slot early, so only "no slot is lost or duplicated" is
    // fixed here.
    assert!(
        matches!(prefill.pool_counts(), (0, 2) | (1, 1) | (2, 0)),
        "slot ownership lost or duplicated: {:?}",
        prefill.pool_counts()
    );
    while !(node.sender.cancelled(first) && node.sender.cancelled(second)) {
        assert!(
            Instant::now() < deadline,
            "a cancellation never reached the encode rank"
        );
        thread::sleep(Duration::from_millis(5));
    }
    let mut done = node.sender.concluded();
    while !(done.contains(&first) && done.contains(&second)) {
        assert!(
            Instant::now() < deadline,
            "a cancelled room stayed parked at the sender"
        );
        thread::sleep(Duration::from_millis(5));
        done.extend(node.sender.concluded());
    }
    // The retirement acks return both slots.
    while prefill.pool_counts() != (2, 0) {
        prefill.release(&[]);
        assert!(
            Instant::now() < deadline,
            "a cancelled lease never retired its slot"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!prefill.awaiting_release());
}

/// A timeout after some items were handed over: the handed slot waits for
/// its copy out, and the item that never landed never leases one.
#[test]
fn a_timeout_after_part_of_a_requests_items_landed_keeps_its_slot() {
    // The fixture's CPU library stands in for the transfer engine.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    // Long enough that a loaded host still lands the first item before the
    // wait expires: only the second item's absence times out.
    let mut prefill = receiver_timeout(library, &pool, 1, 1, 0, false, Duration::from_secs(2));
    let (first_room, second_room) = (130, 131);
    assert!(node.sender.begin(first_room));
    node.sender.send(chunk(&node.ring, first_room, 3));
    // The second item's rows never arrive.
    assert!(node.sender.begin(second_room));
    prefill.stage(
        "r1",
        &[
            item(node.server.port(), first_room, 3),
            EmbeddingItem {
                index: 1,
                ..item(node.server.port(), second_room, 3)
            },
        ],
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let handed = loop {
        let received = prefill.poll();
        if !received.landed.is_empty() {
            break received.landed;
        }
        assert!(Instant::now() < deadline, "the first item never landed");
        thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(prefill.pool_counts(), (0, 0));
    let received = loop {
        let received = prefill.poll();
        if received.codes[0] == 0 {
            break received;
        }
        assert!(Instant::now() < deadline, "the receive never timed out");
        thread::sleep(Duration::from_millis(5));
    };
    assert!(
        received.failures[0]
            .as_deref()
            .is_some_and(|reason| reason.contains("timed out")),
        "the timeout is reported: {:?}",
        received.failures
    );
    prefill.settle(&received.codes);
    // The handed slot still waits for its copy; the other item never leased.
    assert!(prefill.awaiting_release());
    assert_eq!(prefill.pool_counts(), (0, 0));
    let slot = handed[0].items[0].slot.expect("the handed slot");
    prefill.release(&[slot]);
    assert_eq!(prefill.pool_counts(), (1, 0));
    assert!(!prefill.awaiting_release());
}

/// A duplicate room must not touch the original transfer even after the
/// original's item was handed over: its room left `state.rooms` at the
/// hand-over, so the duplicate passes staging and settles on its own room.
#[test]
fn a_duplicate_after_hand_over_cannot_release_the_original_slot() {
    // The fixture's CPU library stands in for the transfer engine.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; 2 * SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 2, 1, 0, false);
    let room = 120;
    assert!(node.sender.begin(room));
    node.sender.send(chunk(&node.ring, room, 3));
    prefill.stage("original", &[item(node.server.port(), room, 3)]);
    let (code, handed) = settle(&mut prefill);
    assert_eq!(code, 2);
    let slot = handed[0].items[0].slot.expect("the handed slot");
    let copied = 3 * HIDDEN as usize * ELEMENT as usize;
    assert_eq!(&pool[..copied], &node.ring[..copied]);
    // The encode rank concluded the room before its success reached here.
    concluded(&mut node.sender, room);

    // The handed room's slot still awaits its copy out, so a duplicate is
    // refused at staging, exactly as before the hand-over, and never waits
    // on a room the encode rank already closed.
    prefill.stage("duplicate", &[item(node.server.port(), room, 3)]);
    let received = prefill.poll();
    assert_eq!(received.codes, vec![0]);
    assert!(
        received.failures[0]
            .as_deref()
            .is_some_and(|reason| reason.contains("duplicate EPD room")),
        "the duplicate is refused: {:?}",
        received.failures
    );
    prefill.settle(&received.codes);
    assert!(prefill.awaiting_release());
    assert_eq!(prefill.pool_counts(), (1, 0));
    // Once the copy out returned the slot, the room can be asked for again.
    prefill.release(&[slot]);
    assert_eq!(prefill.pool_counts(), (2, 0));
    let deadline = Instant::now() + Duration::from_secs(10);
    prefill.stage("retry", &[item(node.server.port(), room, 3)]);
    while node.sender.asks(room) == 0 {
        assert_eq!(prefill.poll().codes, vec![1]);
        assert!(
            Instant::now() < deadline,
            "the retry never published a destination"
        );
        thread::sleep(Duration::from_millis(5));
    }
    prefill.settle(&[0]);
    // The retry's own published lease waits for its retirement ack.
    while prefill.pool_counts() != (2, 0) {
        prefill.release(&[]);
        assert!(Instant::now() < deadline, "the retry's slot never retired");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!prefill.awaiting_release());
    assert_eq!(&pool[..copied], &node.ring[..copied]);
}

/// Two items naming one live room: the second is refused at staging instead
/// of settling on the first item's status (which could publish rows that
/// were never written).
#[test]
fn an_item_reusing_a_live_room_is_refused() {
    // The fixture's CPU library stands in for the transfer engine.
    let native = crate::tests_support::NativeLibrary::new();
    let library = native.path().to_owned();
    let mut node = encode_node(library.clone(), Duration::from_secs(30));
    let pool = vec![0u8; SLOT_BYTES];
    let mut prefill = receiver(library, &pool, 1, 2, 0, true);
    let room = 95;
    assert!(node.sender.begin(room));
    node.sender.send(chunk(&node.ring, room, 4));
    let item = item(node.server.port(), room, 4);
    prefill.stage("r1", &[item.clone(), item]);
    let received = prefill.poll();
    assert_eq!(received.codes[0], 0);
    assert!(
        received.failures[0]
            .as_deref()
            .is_some_and(|reason| reason.contains("duplicate EPD room")),
        "the duplicate room is refused: {:?}",
        received.failures
    );
}
