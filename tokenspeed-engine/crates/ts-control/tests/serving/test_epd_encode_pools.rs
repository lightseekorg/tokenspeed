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

//! The encode loop over the real sender and receiver, with one send slot and
//! one receive slot.
//!
//! The prefill grammar queue can stage an item after the encode intake
//! already admitted a later one, so the only receive slot can go to a cache
//! hit while the earlier miss waits. Handing the miss over first parked it on
//! the only send slot until its prefill rank asked for a receive slot the hit
//! held, and the hit could not take the send slot: a circular wait. The loop
//! now hands an item over only once every prefill rank of its room asked, so
//! the item with the open destination transfers first, whatever order either
//! side processes items in.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use ts_collective::{Group, Listener, Mesh};
use ts_control::{
    encode::{EncodeConfig, EncodeDataPlane, EncodeLoop, EncodedRows, InputLimits, Intake, Ring},
    event_loop::DataPlaneError,
};
use ts_pd::{
    epd::{
        receiver::{PoolRegion, Receiver, ReceiverConfig},
        sender::{Sender, SenderConfig},
    },
    BootstrapServer, EmbeddingItem, EmbeddingReceiver, LandedItem, PeerConfig, Received, Registry,
};
use ts_wire::{Dict, EncodeRequest, Modality, MultimodalDataItem};

use super::native;

const HIDDEN: i64 = 4;
const ELEMENT: i64 = 4;
const ROWS: i64 = 3;
const SLOT_BYTES: usize = 64;
const TIMEOUT: Duration = Duration::from_secs(10);
const MISS_ROOM: u64 = 1;
const HIT_ROOM: u64 = 1000;
const REFUSED_ROOM: u64 = 1001;
const SIBLING_ROOM: u64 = 1002;

/// The bytes one item occupies in a send or receive slot.
fn item_bytes() -> usize {
    (ROWS * HIDDEN * ELEMENT) as usize
}

/// What the data plane fills an item's rows with.
fn pattern(room: u64) -> u8 {
    (room % 250) as u8 + 1
}

fn peer(library: &native::NativeLibrary, regions: Vec<(usize, usize)>, rank: i64) -> PeerConfig {
    PeerConfig {
        library: library.path().to_path_buf(),
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank: rank,
        metrics: None,
    }
}

/// One item, as the prefill rank stages it: the encode node's bootstrap
/// address and the room it receives the embedding under.
fn item(port: u16, room: u64) -> EmbeddingItem {
    EmbeddingItem {
        index: 0,
        host: "127.0.0.1".to_owned(),
        port,
        room,
        rows: ROWS,
    }
}

/// The frontend's request for one item. The gateway sends one item per
/// request.
fn request(request_id: &str, room: u64) -> Vec<Bytes> {
    ts_wire::encode_frames(&EncodeRequest {
        rid: None,
        http_worker_ipc: None,
        request_id: request_id.to_owned(),
        bootstrap_host: "127.0.0.1".to_owned(),
        bootstrap_port: 0,
        bootstrap_room: room,
        items: vec![MultimodalDataItem {
            modality: Modality::Image,
            hash: Some(room),
            pad_value: None,
            offsets: Some(vec![(0, ROWS - 1)]),
            feature: None,
            feature_shm: None,
            model_specific_data: Dict::default(),
            encoded: None,
            encoded_deepstack: None,
            encode_handshake: None,
        }],
    })
}

/// The loop's device side: the cache holds the hit's item, and every item's
/// rows are copied into its send slot.
struct Plane {
    ring: Vec<u8>,
    slot_bytes: usize,
    /// admission -> the room it embeds.
    rooms: HashMap<u64, u64>,
    /// The admissions the loop admitted, in order.
    admitted: mpsc::Sender<u64>,
    released: mpsc::Sender<u64>,
    pending: Vec<(u64, usize)>,
}

impl EncodeDataPlane for Plane {
    fn admit(&mut self, requests: &[(u64, Vec<Bytes>)]) -> Result<Vec<bool>, DataPlaneError> {
        let mut cached = Vec::with_capacity(requests.len());
        for (admission, frames) in requests {
            let request: EncodeRequest = ts_wire::decode_frames(frames)
                .map_err(|error| DataPlaneError(format!("the request does not decode: {error}")))?;
            self.rooms.insert(*admission, request.bootstrap_room);
            cached.push(request.bootstrap_room == HIT_ROOM);
            self.admitted
                .send(*admission)
                .map_err(|_| DataPlaneError("the test stopped listening".to_owned()))?;
        }
        Ok(cached)
    }

    fn encode(&mut self, batch: &[(u64, usize)]) -> Result<(), DataPlaneError> {
        for &(admission, slot) in batch {
            let room = self.rooms[&admission];
            let start = slot * self.slot_bytes;
            self.ring[start..start + item_bytes()].fill(pattern(room));
            self.pending.push((admission, slot));
        }
        Ok(())
    }

    fn release(&mut self, admissions: &[u64]) -> Result<(), DataPlaneError> {
        for admission in admissions {
            self.released
                .send(self.rooms.remove(admission).unwrap())
                .unwrap();
        }
        Ok(())
    }

    fn encoded(&mut self) -> Result<Vec<(u64, Result<EncodedRows, String>)>, DataPlaneError> {
        Ok(std::mem::take(&mut self.pending)
            .into_iter()
            .map(|(admission, _)| {
                (
                    admission,
                    Ok(EncodedRows {
                        rows: ROWS,
                        hidden: HIDDEN,
                        dtype: "torch.float32".to_owned(),
                        nbytes: item_bytes() as u64,
                        deepstack_width: 0,
                        deepstack_nbytes: 0,
                    }),
                )
            })
            .collect())
    }
}

/// The frontend's requests, one round each.
struct Queue(mpsc::Receiver<Vec<Vec<Bytes>>>);

impl Intake for Queue {
    fn receive(&mut self, wait: Duration) -> Vec<Vec<Bytes>> {
        self.0.recv_timeout(wait).unwrap_or_default()
    }

    fn closed(&self) -> bool {
        false
    }
}

/// Stops the loop however the driver ends, a panic included, so the loop's
/// thread never outlives the test.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Poll until the staged request's item lands, then settle it and give its
/// slot back as the data plane would after copying the rows out.
fn land(receiver: &mut Receiver, deadline: Instant) -> LandedItem {
    loop {
        let Received {
            codes,
            landed,
            failures,
        } = receiver.poll();
        if landed.is_empty() {
            assert!(
                Instant::now() < deadline,
                "the item never landed: {failures:?}"
            );
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        assert_eq!(codes, [2], "the receive did not land: {failures:?}");
        receiver.settle(&codes);
        let items: Vec<LandedItem> = landed.into_iter().flat_map(|batch| batch.items).collect();
        let slots: Vec<usize> = items.iter().filter_map(|item| item.slot).collect();
        receiver.release(&slots);
        return items.into_iter().next().expect("a landed item");
    }
}

/// One send slot and one receive slot: the cache hit is staged first although
/// it was admitted later. An intervening two-image request must return the
/// receive slot of its refused item and the input budget of its sibling.
#[test]
fn an_open_destination_chooses_the_transfer_when_each_pool_has_one_slot() {
    let library = native::NativeLibrary::new();
    let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
    let port = server.port();

    let pool = vec![0u8; item_bytes()];
    let mut receiver = Receiver::start_standalone(
        ReceiverConfig {
            tp_size: 1,
            tp_rank: 0,
            hidden: HIDDEN,
            num_deepstack: 0,
            dtype: "torch.float32".to_owned(),
            element_size: ELEMENT,
            shard: false,
            pool: Some(PoolRegion {
                base: pool.as_ptr() as u64,
                slot_bytes: item_bytes() as u64,
                slots: 1,
            }),
            deepstack_pool: None,
            timeout: TIMEOUT,
        },
        peer(&library, Vec::new(), 10),
    )
    .unwrap();

    let (intake_tx, intake_rx) = mpsc::channel::<Vec<Vec<Bytes>>>();
    let (admitted_tx, admitted_rx) = mpsc::channel::<u64>();
    let (released_tx, released_rx) = mpsc::channel::<u64>();
    let plane = Plane {
        ring: vec![0u8; SLOT_BYTES],
        slot_bytes: SLOT_BYTES,
        rooms: HashMap::new(),
        admitted: admitted_tx,
        released: released_tx,
        pending: Vec::new(),
    };
    let ring_base = plane.ring.as_ptr() as u64;
    let sender = Sender::start(SenderConfig {
        peer: peer(
            &library,
            vec![(plane.ring.as_ptr() as usize, plane.ring.len())],
            0,
        ),
        bootstrap_url: format!("http://127.0.0.1:{port}/route"),
        tp_size: 1,
        bootstrap_timeout: TIMEOUT * 10,
        transfer_workers: 1,
    })
    .unwrap();

    let listener = Listener::bind("127.0.0.1").unwrap();
    let addresses = vec![format!("127.0.0.1:{}", listener.port().unwrap())];
    let mesh = Mesh::connect(0, listener, &addresses, Duration::from_secs(5)).unwrap();
    let group = Group::new(0, vec![0], 0).unwrap();
    let mut encode = EncodeLoop::new(
        EncodeConfig {
            max_batch_tokens: 64,
            max_batch_items: 4,
            ring: Ring {
                slots: 1,
                slot_bytes: SLOT_BYTES as u64,
                base: ring_base,
                deepstack_slot_bytes: 0,
                deepstack_base: 0,
            },
        },
        plane,
        sender,
        Some(Box::new(Queue(intake_rx)) as Box<dyn Intake + Send>),
        mesh,
        group,
    )
    .with_input_limits(InputLimits {
        items: 2,
        ..InputLimits::default()
    });

    let stop = AtomicBool::new(false);
    let stop_ref = &stop;
    let deadline = Instant::now() + TIMEOUT;
    thread::scope(|scope| {
        let driver = scope.spawn(move || {
            let _stop = StopOnDrop(stop_ref);
            // Fill the encoder with one unrelated miss and the second image.
            intake_tx
                .send(vec![
                    request("miss", MISS_ROOM),
                    request("second-image", SIBLING_ROOM),
                    request("over-limit", REFUSED_ROOM),
                ])
                .unwrap();
            assert_eq!(admitted_rx.recv_timeout(TIMEOUT).unwrap(), 1);
            assert_eq!(admitted_rx.recv_timeout(TIMEOUT).unwrap(), 2);
            // Prefill can ask for its slot after the encoder refused the
            // room. It must observe a transfer failure before the timeout.
            let mut sibling = item(port, SIBLING_ROOM);
            sibling.index = 1;
            receiver.stage("two-images", &[item(port, REFUSED_ROOM), sibling]);
            loop {
                let result = receiver.poll();
                assert!(Instant::now() < deadline, "refusal did not reach prefill");
                assert!(result.landed.is_empty());
                if result.codes == [0] {
                    assert_eq!(
                        result.failures[0].as_deref(),
                        Some("encode failed to send embedding")
                    );
                    receiver.settle(&result.codes);
                    break;
                }
                assert_eq!(result.codes, [1]);
                thread::sleep(Duration::from_millis(2));
            }
            // The only receive slot was busy with the refused image. Its
            // sibling must leave the encoder without ever getting a slot.
            assert_eq!(released_rx.recv_timeout(TIMEOUT).unwrap(), SIBLING_ROOM);
            intake_tx.send(vec![request("hit", HIT_ROOM)]).unwrap();
            assert_eq!(admitted_rx.recv_timeout(TIMEOUT).unwrap(), 3);
            // The hit can transfer first even though the miss arrived earlier.
            receiver.stage("hit", &[item(port, HIT_ROOM)]);
            let landed = land(&mut receiver, deadline);
            assert_eq!(
                (landed.slot, landed.row_start, landed.row_count, landed.rows),
                (Some(0), 0, ROWS, ROWS)
            );
            assert_eq!(pool[..item_bytes()], vec![pattern(HIT_ROOM); item_bytes()]);
            // The hit's slot is back, so the miss's destination opens and the
            // send slot it takes is the one the hit just returned.
            receiver.stage("miss", &[item(port, MISS_ROOM)]);
            let landed = land(&mut receiver, deadline);
            assert_eq!((landed.slot, landed.row_count), (Some(0), ROWS));
            assert_eq!(pool[..item_bytes()], vec![pattern(MISS_ROOM); item_bytes()]);
        });
        encode.run(&stop).expect("the encode loop failed");
        driver.join().unwrap();
    });
}
