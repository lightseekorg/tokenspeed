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

use super::*;
use ts_pd::{
    epd::{
        receiver::{PoolRegion, Receiver, ReceiverConfig},
        sender::{Sender, SenderConfig},
    },
    BootstrapServer, EmbeddingChunk, EmbeddingSender, PeerConfig, Registry,
};

use super::native;

#[tokio::test(flavor = "multi_thread")]
async fn epd_memory_release_waits_for_remote_write_retirement_after_request_failure() {
    let library = native::NativeLibrary::new();
    // `epd_request`'s image covers two prompt tokens.
    let source = vec![0x41u8; 2];
    let destination = vec![0x5au8; 2];
    let peer = |regions| PeerConfig {
        library: library.path().to_path_buf(),
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank: 0,
        memory_owner: None,
        metrics: None,
    };
    let (server, mut sender, receiver) = tokio::task::block_in_place(|| {
        let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
        let sender = Sender::start(SenderConfig {
            peer: peer(vec![(source.as_ptr() as usize, source.len())]),
            bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
            tp_size: 1,
            bootstrap_timeout: Duration::from_secs(60),
            transfer_workers: 1,
        })
        .unwrap();
        let receiver = Receiver::start_standalone(
            ReceiverConfig {
                tp_size: 1,
                tp_rank: 0,
                hidden: 1,
                num_deepstack: 0,
                dtype: "torch.uint8".to_owned(),
                element_size: 1,
                shard: false,
                pool: Some(PoolRegion {
                    base: destination.as_ptr() as u64,
                    slot_bytes: 2,
                    slots: 1,
                }),
                deepstack_pool: None,
                timeout: Duration::from_secs(1),
            },
            peer(Vec::new()),
        )
        .unwrap();
        (server, sender, receiver)
    });
    let engine = start_ranks_with(
        Layout::Single,
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            epd_receivers: Some(Arc::new(Mutex::new(vec![Some(receiver)]))),
            ..Setup::default()
        },
    )
    .await;
    library.block_writes();
    assert!(sender.begin(7));
    sender.send(EmbeddingChunk {
        room: 7,
        source: source.as_ptr() as u64,
        rows: 2,
        hidden: 1,
        dtype: "torch.uint8".to_owned(),
        nbytes: 2,
        deepstack_source: 0,
        deepstack_width: 0,
        deepstack_nbytes: 0,
        rvq_bytes: None,
    });
    let mut request = epd_request("native-epd");
    let handshake = request.multimodal_inputs.as_mut().unwrap().mm_items[0]
        .encode_handshake
        .as_mut()
        .unwrap();
    for (key, value) in &mut handshake.0 {
        if *key == Value::from("bootstrap_port") {
            *value = Value::from(server.port() as i64);
        }
    }
    let output = run(&engine.client, request);
    tokio::pin!(output);
    tokio::select! {
        result = &mut output => panic!("request ended before its native write started: {result:?}"),
        _ = async {
            while !library.wait_write_entered(Duration::ZERO) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        } => {}
    }
    let output = tokio::time::timeout(Duration::from_secs(5), output)
        .await
        .unwrap();
    assert_eq!(
        output.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    let release = control(&engine, memory_request(true, None, None));
    tokio::pin!(release);
    tokio::select! {
        result = &mut release => panic!("memory released before the remote write retired: {result:?}"),
        _ = tokio::time::sleep(Duration::from_millis(100)) => {}
    }
    assert!(engine.ranks[0].device_ops.lock().unwrap().is_empty());
    library.release_writes();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), release)
            .await
            .unwrap(),
        [("ReleaseMemoryOccupationReqOutput", true)],
    );
    assert_eq!(destination, source);
}

#[tokio::test(flavor = "multi_thread")]
async fn epd_empty_shard_cancellation_does_not_block_replica_memory_release() {
    let library = native::NativeLibrary::new();
    let source = vec![0x41u8; 1];
    let destinations = [vec![0x5au8; 1], vec![0x5au8; 1]];
    let peer = |rank, regions| PeerConfig {
        library: library.path().to_path_buf(),
        local_ip: "127.0.0.1".to_owned(),
        protocol: "ascend_direct".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank: rank,
        memory_owner: None,
        metrics: None,
    };
    let (server, mut sender, _encoder_lifetime, messages, receivers) =
        tokio::task::block_in_place(|| {
            let server = BootstrapServer::start(0, Registry::Addresses).unwrap();
            let sender = Sender::start(SenderConfig {
                peer: peer(0, vec![(source.as_ptr() as usize, source.len())]),
                bootstrap_url: format!("http://127.0.0.1:{}/route", server.port()),
                tp_size: 2,
                bootstrap_timeout: Duration::from_secs(60),
                transfer_workers: 1,
            })
            .unwrap();
            // Only the lost encoder's network boundary is replaced. It accepts
            // the zero-row destination and cancellations without replying.
            let (incoming, messages) = std::sync::mpsc::channel();
            let absent = ts_pd::Sockets::start("127.0.0.1", incoming).unwrap();
            ureq::put(&format!("http://127.0.0.1:{}/route", server.port()))
                .timeout(Duration::from_secs(5))
                .set("Content-Type", "application/json")
                .send_string(
                    &serde_json::json!({
                        "role": "Prefill", "world_size": 2, "dp_size": 1,
                        "rank_ip": "127.0.0.1", "rank_port": absent.port(), "engine_rank": 1
                    })
                    .to_string(),
                )
                .unwrap();
            let receivers = destinations
                .iter()
                .enumerate()
                .map(|(rank, destination)| {
                    Some(
                        Receiver::start_standalone(
                            ReceiverConfig {
                                tp_size: 2,
                                tp_rank: rank as i64,
                                hidden: 1,
                                num_deepstack: 0,
                                dtype: "torch.uint8".to_owned(),
                                element_size: 1,
                                shard: true,
                                pool: Some(PoolRegion {
                                    base: destination.as_ptr() as u64,
                                    slot_bytes: 1,
                                    slots: 1,
                                }),
                                deepstack_pool: None,
                                timeout: Duration::from_secs(1),
                            },
                            peer(rank as i64, Vec::new()),
                        )
                        .unwrap(),
                    )
                })
                .collect();
            // Socket teardown runs its own runtime. Its channel-owned lifetime
            // keeps cleanup off the async test thread, including on a test panic.
            let (lifetime, ended) = std::sync::mpsc::channel::<()>();
            std::thread::spawn(move || {
                let _ = ended.recv();
                drop(absent);
            });
            (server, sender, lifetime, messages, receivers)
        });
    let engine = start_ranks_with(
        Layout::Tp(2),
        0,
        Tiers::DeviceOnly,
        Setup {
            epd_receive_enabled: true,
            epd_receivers: Some(Arc::new(Mutex::new(receivers))),
            replica_memory_transitions: true,
            ..Setup::default()
        },
    )
    .await;
    assert!(sender.begin(7));
    sender.send(EmbeddingChunk {
        room: 7,
        source: source.as_ptr() as u64,
        rows: 1,
        hidden: 1,
        dtype: "torch.uint8".to_owned(),
        nbytes: 1,
        deepstack_source: 0,
        deepstack_width: 0,
        deepstack_nbytes: 0,
        rvq_bytes: None,
    });
    let mut request = epd_request("empty-epd");
    let item = &mut request.multimodal_inputs.as_mut().unwrap().mm_items[0];
    item.offsets = Some(vec![(0, 0)]);
    for (key, value) in &mut item.encode_handshake.as_mut().unwrap().0 {
        if *key == Value::from("bootstrap_port") {
            *value = Value::from(server.port() as i64);
        }
    }
    let output = tokio::time::timeout(Duration::from_secs(5), run(&engine.client, request))
        .await
        .unwrap();
    assert_eq!(
        output.last().unwrap().finish_reason.as_deref(),
        Some("abort")
    );
    assert_eq!(destinations[0], source);
    assert_eq!(destinations[1], vec![0x5a]);
    let empty = messages
        .try_iter()
        .find_map(|frames| ts_pd::epd::TransferInfo::from_frames(&frames).ok())
        .expect("the empty destination was published");
    assert_eq!(empty.rows, 0);
    // Neither the failure nor the collective memory release obtains an ACK
    // from rank 1, whose destination never leased a receive slot.
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        control(&engine, memory_request(true, None, None)),
    )
    .await
    .unwrap();
    assert!(
        !result.is_empty() && result.iter().all(|(_, ok)| *ok),
        "{result:?}"
    );
    for rank in &engine.ranks {
        assert_eq!(
            *rank.device_ops.lock().unwrap(),
            ["release kv_cache,weights"]
        );
    }
    let retry =
        tokio::task::block_in_place(|| messages.recv_timeout(Duration::from_secs(3))).unwrap();
    assert!(ts_pd::epd::TransferInfo::is_cancel(&retry));
    assert_eq!(
        ts_pd::epd::TransferInfo::from_frames(&retry[1..]).unwrap(),
        empty
    );
}
