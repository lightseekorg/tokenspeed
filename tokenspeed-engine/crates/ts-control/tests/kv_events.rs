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

//! The KV event publisher against the Python one: the payload bytes
//! (`tests/fixtures/kv_events.hex`, from `pd/kv_events.py`) and the PUB and
//! replay protocol a subscriber speaks.

use std::time::Duration;

use bytes::Bytes;
use ts_control::kv_events::{
    encode_batch, encode_coalesced_batch, KvEventPublisher, KvEventsConfig,
    DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
};
use ts_scheduler::{KvEventBatch, KvEventView};
use zeromq::{DealerSocket, Socket, SocketRecv, SocketSend, SubSocket, ZmqMessage};

fn fixture_batch() -> Vec<KvEventView> {
    vec![
        KvEventView {
            stored: true,
            block_hashes: vec![11, (1 << 63) + 5],
            has_parent: true,
            parent_block_hash: 7,
            token_ids: (1..=8).collect(),
            block_size: 4,
            medium: 0,
            ..Default::default()
        },
        KvEventView {
            stored: true,
            block_hashes: vec![u64::MAX],
            token_ids: vec![9, 10, 11, 12],
            block_size: 4,
            medium: 0,
            ..Default::default()
        },
        KvEventView {
            stored: false,
            block_hashes: vec![11, 3],
            medium: 0,
            ..Default::default()
        },
        KvEventView {
            stored: true,
            block_hashes: vec![13],
            has_parent: true,
            parent_block_hash: 11,
            token_ids: vec![5, 6, 7, 8],
            block_size: 4,
            medium: 1,
            ..Default::default()
        },
        KvEventView {
            stored: false,
            block_hashes: vec![13],
            medium: 1,
            ..Default::default()
        },
    ]
}

#[test]
fn a_batch_encodes_as_the_python_publisher_s() {
    let path = format!(
        "{}/tests/fixtures/kv_events.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let expected = std::fs::read_to_string(path).unwrap();
    let encoded: String = encode_batch(
        1_700_000_000.25,
        &KvEventBatch::from_events(&fixture_batch()),
        1,
    )
    .iter()
    .map(|byte| format!("{byte:02x}"))
    .collect();
    assert_eq!(encoded, expected.trim());
}

fn grouped_fixture_batch() -> Vec<KvEventView> {
    vec![
        KvEventView {
            stored: true,
            block_hashes: vec![11, (1 << 63) + 5],
            has_parent: true,
            parent_block_hash: 7,
            token_ids: (1..=8).collect(),
            block_size: 4,
            medium: 0,
            has_group: true,
            group_idx: 0,
            spec_kind: 1, // full_attention
            sliding_window: 0,
        },
        KvEventView {
            stored: true,
            block_hashes: vec![(1 << 63) + 5],
            has_parent: true,
            parent_block_hash: 11,
            token_ids: vec![5, 6, 7, 8],
            block_size: 4,
            medium: 0,
            has_group: true,
            group_idx: 1,
            spec_kind: 3, // sliding_window
            sliding_window: 128,
        },
        KvEventView {
            stored: true,
            block_hashes: vec![(1 << 63) + 5],
            has_parent: true,
            parent_block_hash: 11,
            token_ids: vec![5, 6, 7, 8],
            block_size: 4,
            medium: 1,
            has_group: true,
            group_idx: 2,
            spec_kind: 5, // mamba
            sliding_window: 0,
        },
        KvEventView {
            stored: false,
            block_hashes: vec![11, 3],
            medium: 0,
            has_group: true,
            group_idx: 0,
            ..Default::default()
        },
        KvEventView {
            stored: false,
            block_hashes: vec![(1 << 63) + 5],
            medium: 1,
            has_group: true,
            group_idx: 2,
            ..Default::default()
        },
    ]
}

#[test]
fn a_grouped_hybrid_batch_encodes_as_the_python_msgspec_schema() {
    let path = format!(
        "{}/tests/fixtures/kv_events_grouped.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let expected = std::fs::read_to_string(path).unwrap();
    let encoded: String = encode_batch(
        1_700_000_000.5,
        &KvEventBatch::from_events(&grouped_fixture_batch()),
        1,
    )
    .iter()
    .map(|byte| format!("{byte:02x}"))
    .collect();
    assert_eq!(encoded, expected.trim());
}

fn free_port() -> u16 {
    static USED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u16>>> =
        std::sync::OnceLock::new();
    let used = USED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let mut guard = used.lock().unwrap();
    loop {
        let port = std::net::TcpListener::bind("0.0.0.0:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        if guard.insert(port) {
            return port;
        }
    }
}

#[test]
fn subscribers_receive_batches_and_replay_them() {
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 8,
            max_queue_size: 64,
            topic: "kv".to_owned(),
            per_group_events: false,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });
    // A PUB socket drops batches until the subscription arrives: publish
    // until one lands.
    let received = loop {
        // From the control thread, outside any runtime, as the loop does.
        publisher.publish(KvEventBatch::from_events(&fixture_batch()[2..]));
        let received = runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
        });
        if let Ok(Ok(message)) = received {
            break message.into_vec();
        }
    };
    assert_eq!(received.len(), 3);
    assert_eq!(received[0], Bytes::from_static(b"kv"));
    let seq = u64::from_be_bytes(received[1].as_ref().try_into().unwrap());

    // Replay from that batch: it and every later one, then the end marker.
    let replayed = runtime.block_on(async {
        let mut client = DealerSocket::new();
        client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
        client.send(request).await.unwrap();
        let mut seqs = Vec::new();
        loop {
            let frames = client.recv().await.unwrap().into_vec();
            assert_eq!(frames.len(), 3, "[delimiter, seq, payload]");
            let replayed = i64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
            if replayed == -1 {
                return seqs;
            }
            seqs.push(replayed as u64);
        }
    });
    assert_eq!(replayed.first(), Some(&seq));
    assert!(replayed.windows(2).all(|pair| pair[1] == pair[0] + 1));
}

#[test]
fn slow_replay_client_does_not_starve_live_pub_stream() {
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 128,
            max_queue_size: 256,
            topic: "kv".to_owned(),
            per_group_events: false,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });
    // Establish live PUB delivery.
    let first_seq = loop {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        if let Ok(Ok(msg)) = runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
        }) {
            let frames = msg.into_vec();
            break u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
        }
    };
    // Fill the replay buffer with 100 large (~160 KB) batches (~16 MB total) so
    // an unread replay stream fills loopback TCP send/recv buffers and exerts
    // real backpressure on the replay socket.
    let large_tokens: Vec<i32> = (100_000..132_768).collect();
    let large_batch_views = vec![KvEventView {
        stored: true,
        block_hashes: vec![42],
        token_ids: large_tokens,
        block_size: 32_768,
        medium: 0,
        ..Default::default()
    }];
    let large_count = 100usize;
    for _ in 0..large_count {
        publisher.publish(KvEventBatch::from_events(&large_batch_views));
    }
    let mut latest_seq = first_seq;
    for _ in 0..large_count {
        let frames = runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(5), subscriber.recv())
                    .await
                    .expect("timed out draining large batches on live SUB")
                    .unwrap()
            })
            .into_vec();
        latest_seq = u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
    }

    // Start a replay request, read exactly one frame to prove the replay worker
    // is actively streaming, then stop reading while keeping the peer connected
    // so the replay stream hits TCP backpressure.
    let _stalled_replay_client = runtime.block_on(async {
        let mut client = DealerSocket::new();
        client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&first_seq.to_be_bytes()));
        client.send(request).await.unwrap();
        let first_reply = tokio::time::timeout(Duration::from_secs(2), client.recv())
            .await
            .expect("replay worker did not start streaming")
            .unwrap()
            .into_vec();
        assert_eq!(
            u64::from_be_bytes(first_reply[1].as_ref().try_into().unwrap()),
            first_seq
        );
        tokio::time::sleep(Duration::from_millis(150)).await;
        client
    });

    // Live publishing must remain responsive while the stalled replay peer
    // stays connected and backpressures the replay worker.
    for step in 1..=4u64 {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        let next_frames = runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(2), subscriber.recv())
                    .await
                    .expect("live PUB stream stalled behind backpressured replay client")
                    .unwrap()
            })
            .into_vec();
        let next_seq = u64::from_be_bytes(next_frames[1].as_ref().try_into().unwrap());
        assert_eq!(next_seq, latest_seq + step);
    }
}

#[test]
fn replay_endpoint_with_zero_buffer_steps_replies_with_end_marker_only() {
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 0,
            max_queue_size: 16,
            topic: "kv".to_owned(),
            per_group_events: false,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });
    // Publish and observe live delivery so next_seq > 0 while buffer_steps == 0.
    loop {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        if runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
            })
            .is_ok()
        {
            break;
        }
    }

    let first_reply = runtime.block_on(async {
        let mut client = DealerSocket::new();
        client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&0u64.to_be_bytes()));
        client.send(request).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), client.recv())
            .await
            .expect("timed out waiting for END_SEQ from zero-buffer replay endpoint")
            .unwrap()
            .into_vec()
    });
    assert_eq!(first_reply.len(), 3);
    assert_eq!(
        i64::from_be_bytes(first_reply[1].as_ref().try_into().unwrap()),
        -1,
        "buffer_steps == 0 must reply immediately with END_SEQ and no buffered batches"
    );
    assert!(first_reply[2].is_empty());
}

#[test]
fn stalled_live_subscriber_drop_cancels_pub_send_and_allows_immediate_rebind() {
    let port = free_port();
    let config = KvEventsConfig {
        endpoint: format!("tcp://*:{port}"),
        replay_endpoint: None,
        buffer_steps: 0,
        max_queue_size: 512,
        topic: "kv".to_owned(),
        per_group_events: false,
    };
    let publisher = KvEventPublisher::start(&config, 0).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut stalled_sub = SubSocket::new();
    runtime.block_on(async {
        stalled_sub
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        stalled_sub.subscribe("").await.unwrap();
    });
    // Handshake so the server registers `stalled_sub`'s subscription.
    loop {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        if runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_millis(200), stalled_sub.recv()).await
            })
            .is_ok()
        {
            break;
        }
    }

    // Stop reading from `stalled_sub` and flood large (~160 KB) batches until
    // the PUB worker visibly stalls on TCP send backpressure.
    let large_tokens: Vec<i32> = (100_000..132_768).collect();
    let large_batch_views = vec![KvEventView {
        stored: true,
        block_hashes: vec![77],
        token_ids: large_tokens,
        block_size: 32_768,
        medium: 0,
        ..Default::default()
    }];
    let progress = publisher.progress();
    let mut stalled = false;
    for _ in 0..256 {
        publisher.publish(KvEventBatch::from_events(&large_batch_views));
        if progress.snapshot().pending_batches >= 16 {
            std::thread::sleep(Duration::from_millis(50));
            if progress.snapshot().pending_batches >= 10 {
                stalled = true;
                break;
            }
        }
    }
    assert!(
        stalled,
        "expected unread live subscriber to backpressure PUB worker"
    );

    // Dropping the publisher while `stalled_sub` remains alive must cancel the
    // stalled PUB send, drop its socket and Tokio runtime inside the shutdown
    // budget, and release the TCP listener so an immediate rebind succeeds.
    let drop_start = std::time::Instant::now();
    drop(publisher);
    assert!(
        drop_start.elapsed() < Duration::from_secs(2),
        "publisher drop exceeded shutdown budget under stalled subscriber: {:?}",
        drop_start.elapsed()
    );

    let replacement = KvEventPublisher::start(&config, 0)
        .expect("replacement publisher failed to immediately rebind same PUB address");
    drop(stalled_sub);

    let mut fresh_sub = SubSocket::new();
    runtime.block_on(async {
        fresh_sub
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        fresh_sub.subscribe("").await.unwrap();
    });
    let delivered = (0..20).any(|_| {
        replacement.publish(KvEventBatch::from_events(&fixture_batch()));
        runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_millis(100), fresh_sub.recv()).await
            })
            .is_ok()
    });
    assert!(
        delivered,
        "replacement publisher on rebound port must deliver live events"
    );
}

#[test]
fn disconnected_backpressured_replay_client_does_not_deadlock_live_pub() {
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 128,
            max_queue_size: 256,
            topic: "kv".to_owned(),
            per_group_events: false,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });

    // Establish live PUB delivery.
    let first_seq = loop {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        if let Ok(Ok(msg)) = runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
        }) {
            let frames = msg.into_vec();
            break u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
        }
    };

    // Publish 100 large (~160 KB) batches (~16 MB total) so replaying from
    // `first_seq` fills loopback TCP send/recv buffers and triggers send
    // backpressure on the replay socket.
    let large_tokens: Vec<i32> = (100_000..132_768).collect();
    let large_batch_views = vec![KvEventView {
        stored: true,
        block_hashes: vec![42],
        token_ids: large_tokens,
        block_size: 32_768,
        medium: 0,
        ..Default::default()
    }];
    let large_count = 100usize;
    for _ in 0..large_count {
        publisher.publish(KvEventBatch::from_events(&large_batch_views));
    }
    let mut latest_seq = first_seq;
    for _ in 0..large_count {
        let frames = runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(5), subscriber.recv())
                    .await
                    .expect("timed out draining large batches on live SUB")
                    .unwrap()
            })
            .into_vec();
        latest_seq = u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
    }

    // Request full replay from a client that never reads, wait briefly so the
    // replay stream hits TCP backpressure, then disconnect it mid-replay.
    runtime.block_on(async {
        let mut unread_client = DealerSocket::new();
        unread_client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&first_seq.to_be_bytes()));
        unread_client.send(request).await.unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        drop(unread_client);
    });

    // Live PUB must continue delivering events immediately without deadlocking.
    publisher.publish(KvEventBatch::from_events(&fixture_batch()));
    let next_frames = runtime
        .block_on(async {
            tokio::time::timeout(Duration::from_secs(2), subscriber.recv())
                .await
                .expect("live PUB deadlocked after backpressured replay client disconnected")
                .unwrap()
        })
        .into_vec();
    let next_seq = u64::from_be_bytes(next_frames[1].as_ref().try_into().unwrap());
    assert_eq!(next_seq, latest_seq + 1);

    // A subsequent valid replay client must succeed cleanly and receive the
    // requested tail + END_SEQ marker.
    let tail_start = latest_seq.saturating_sub(2);
    let replayed = runtime.block_on(async {
        let mut client = DealerSocket::new();
        client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut request = ZmqMessage::from(Bytes::new());
        request.push_back(Bytes::copy_from_slice(&tail_start.to_be_bytes()));
        client.send(request).await.unwrap();
        let mut seqs = Vec::new();
        loop {
            let frames = tokio::time::timeout(Duration::from_secs(10), client.recv())
                .await
                .expect("subsequent valid replay client stalled or deadlocked")
                .unwrap()
                .into_vec();
            assert_eq!(frames.len(), 3, "[delimiter, seq, payload]");
            let seq = i64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
            if seq == -1 {
                return seqs;
            }
            seqs.push(seq as u64);
        }
    });
    let expected: Vec<u64> = (tail_start..=next_seq).collect();
    assert_eq!(replayed, expected);
}

#[test]
fn burst_of_over_16_replay_clients_all_complete_without_drops() {
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 32,
            max_queue_size: 64,
            topic: "kv".to_owned(),
            per_group_events: false,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });

    let first_seq = loop {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
        if let Ok(Ok(msg)) = runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
        }) {
            let frames = msg.into_vec();
            break u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
        }
    };
    let extra = 8usize;
    for _ in 0..extra {
        publisher.publish(KvEventBatch::from_events(&fixture_batch()));
    }
    let mut latest_seq = first_seq;
    for _ in 0..extra {
        let frames = runtime
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(2), subscriber.recv())
                    .await
                    .unwrap()
                    .unwrap()
            })
            .into_vec();
        latest_seq = u64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
    }
    let expected: Vec<u64> = (first_seq..=latest_seq).collect();

    // Send 20 concurrent replay requests (> old 16 cap) before draining any
    // replies; every client must receive all expected batches + END_SEQ.
    const CLIENT_COUNT: usize = 20;
    let results = runtime.block_on(async {
        let mut clients = Vec::with_capacity(CLIENT_COUNT);
        for _ in 0..CLIENT_COUNT {
            let mut client = DealerSocket::new();
            client
                .connect(&format!("tcp://127.0.0.1:{replay_port}"))
                .await
                .unwrap();
            let mut request = ZmqMessage::from(Bytes::new());
            request.push_back(Bytes::copy_from_slice(&first_seq.to_be_bytes()));
            client.send(request).await.unwrap();
            clients.push(client);
        }
        let mut all_seqs = Vec::with_capacity(CLIENT_COUNT);
        for mut client in clients {
            let mut seqs = Vec::new();
            loop {
                let frames = tokio::time::timeout(Duration::from_secs(10), client.recv())
                    .await
                    .expect("queued replay client was dropped or timed out")
                    .unwrap()
                    .into_vec();
                assert_eq!(frames.len(), 3, "[delimiter, seq, payload]");
                let seq = i64::from_be_bytes(frames[1].as_ref().try_into().unwrap());
                if seq == -1 {
                    break;
                }
                seqs.push(seq as u64);
            }
            all_seqs.push(seqs);
        }
        all_seqs
    });

    assert_eq!(results.len(), CLIENT_COUNT);
    for (idx, seqs) in results.iter().enumerate() {
        assert_eq!(seqs, &expected, "replay client {idx} mismatch");
    }
}

#[test]
fn an_owned_batch_can_be_encoded_after_its_input_is_gone_on_another_thread() {
    let input = fixture_batch();
    let expected = encode_batch(17.5, &KvEventBatch::from_events(&input), 3);
    let batch = KvEventBatch::from_events(&input);
    drop(input);
    let encoded = std::thread::spawn(move || encode_batch(17.5, &batch, 3))
        .join()
        .unwrap();
    assert_eq!(encoded, expected);
}

#[test]
#[should_panic(expected = "an absent parent must not carry a hash")]
fn batching_rejects_a_hash_that_an_absent_parent_would_discard() {
    let mut events = fixture_batch();
    events[0].has_parent = false;
    events[0].parent_block_hash = 17;
    KvEventBatch::from_events(&events);
}

#[test]
#[should_panic(expected = "a removal must not carry a store payload")]
fn batching_rejects_tokens_that_a_removal_would_discard() {
    let mut events = fixture_batch();
    events[0].stored = false;
    events[0].has_parent = false;
    events[0].parent_block_hash = 0;
    KvEventBatch::from_events(&events);
}

#[test]
fn coalesced_batch_decodes_cleanly_as_vllm_msgpack_and_reduces_event_count() {
    let mut input = Vec::new();
    for i in 1..=260u64 {
        input.push(KvEventView {
            stored: true,
            block_hashes: vec![i],
            has_parent: i > 1,
            parent_block_hash: i.saturating_sub(1),
            token_ids: vec![
                (i * 4) as i32,
                (i * 4 + 1) as i32,
                (i * 4 + 2) as i32,
                (i * 4 + 3) as i32,
            ],
            block_size: 4,
            medium: 0,
            ..Default::default()
        });
    }
    let batch = KvEventBatch::from_events(&input);
    let raw = encode_batch(42.5, &batch, 2);
    let coalesced = encode_coalesced_batch(42.5, &batch, 2, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS);
    assert!(
        coalesced.len() < raw.len(),
        "coalesced payload ({}) should be smaller than raw ({})",
        coalesced.len(),
        raw.len()
    );
    // Top-level msgpack array: [timestamp (f64), [3 BlockStored events], dp_rank=2]
    assert_eq!(coalesced[0], 0x93);
    assert_eq!(coalesced[1], 0xcb);
    assert_eq!(
        coalesced[10], 0x93,
        "260 blocks should coalesce into 3 events (128+128+4)"
    );
}

#[test]
fn interleaved_three_tier_removed_wire_encoding_preserves_prefix_tree_equivalence() {
    use ts_scheduler::KvEventView;

    let store = |h: u64, parent: Option<u64>, medium: u8| KvEventView {
        stored: true,
        block_hashes: vec![h],
        has_parent: parent.is_some(),
        parent_block_hash: parent.unwrap_or(0),
        token_ids: vec![(h * 2) as i32, (h * 2 + 1) as i32],
        block_size: 2,
        medium,
        ..Default::default()
    };
    let remove = |hashes: Vec<u64>, medium: u8| KvEventView {
        stored: false,
        block_hashes: hashes,
        medium,
        ..Default::default()
    };

    // Batch 1: populate 160 depths across Device(0), Host(1), and Disk(2).
    let mut populate_views = Vec::with_capacity(160 * 3);
    for depth in 0u64..160 {
        let parent = (depth > 0).then_some(depth);
        let h = depth + 1;
        populate_views.push(store(h, parent, 0));
        populate_views.push(store(h, parent, 1));
        populate_views.push(store(h, parent, 2));
    }
    let populate_batch = KvEventBatch::from_events(&populate_views);

    // Batch 2: multi-phase interleaved 3-tier Removed -> Stored -> Removed + empty barriers.
    let mut evict_views = Vec::new();
    evict_views.push(remove(Vec::new(), 1)); // leading empty barrier
    for depth in (20u64..160).rev() {
        let h = depth + 1;
        evict_views.push(remove(vec![h], 2));
        evict_views.push(remove(vec![h], 1));
        evict_views.push(remove(vec![h], 0));
    }
    evict_views.push(remove(Vec::new(), 0)); // consecutive empty barriers
    evict_views.push(remove(Vec::new(), 2));
    // Re-store block 21 on Host in the middle to enforce phase boundary.
    evict_views.push(store(21, Some(20), 1));
    // Second Removed phase after Stored: interleaved Host/Disk removals + trailing empty barrier.
    for depth in (10u64..20).rev() {
        let h = depth + 1;
        evict_views.push(remove(vec![h], 1));
        evict_views.push(remove(vec![h], 2));
    }
    evict_views.push(remove(Vec::new(), 0));
    let evict_batch = KvEventBatch::from_events(&evict_views);

    // max_blocks = 0/1 must match raw encode_batch byte-for-byte.
    assert_eq!(
        encode_coalesced_batch(10.0, &evict_batch, 3, 0),
        encode_batch(10.0, &evict_batch, 3)
    );
    assert_eq!(
        encode_coalesced_batch(10.0, &evict_batch, 3, 1),
        encode_batch(10.0, &evict_batch, 3)
    );

    let mut raw_tree = ReferencePrefixTree::default();
    let mut coalesced_tree = ReferencePrefixTree::default();
    for (step, batch) in [&populate_batch, &evict_batch].iter().enumerate() {
        let raw_bytes = encode_batch(step as f64, batch, 3);
        let coalesced_bytes =
            encode_coalesced_batch(step as f64, batch, 3, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS);
        let (ts_raw, raw_events, dp_raw) = decode_wire_batch(&raw_bytes);
        let (ts_coal, coal_events, dp_coal) = decode_wire_batch(&coalesced_bytes);
        assert_eq!(ts_raw, ts_coal);
        assert_eq!(dp_raw, dp_coal);
        if step == 1 {
            // Phase 1: 1 leading empty + 6 chunks (140 -> 128+12 per medium) + 2 middle empties
            // + 1 Stored + Phase 2: 2 chunks (fixed Disk[10] before Host[10] even though Host
            // appeared first in raw input) + 1 trailing empty = 13 events (down from 445 raw).
            assert_eq!(raw_events.len(), 445);
            assert_eq!(coal_events.len(), 13);
            assert_eq!(
                coal_events[1],
                DecodedEvent::Removed {
                    hashes: (33u64..=160).rev().collect(),
                    medium: Some("DISK".to_owned()),
                }
            );
            assert_eq!(
                coal_events[2],
                DecodedEvent::Removed {
                    hashes: (21u64..=32).rev().collect(),
                    medium: Some("DISK".to_owned()),
                }
            );
            assert_eq!(
                coal_events[10],
                DecodedEvent::Removed {
                    hashes: (11u64..=20).rev().collect(),
                    medium: Some("DISK".to_owned()),
                }
            );
            assert_eq!(
                coal_events[11],
                DecodedEvent::Removed {
                    hashes: (11u64..=20).rev().collect(),
                    medium: Some("CPU_PINNED".to_owned()),
                }
            );
        }
        raw_tree.apply_batch(&raw_events);
        coalesced_tree.apply_batch(&coal_events);
        assert_eq!(
            raw_tree, coalesced_tree,
            "3-tier prefix tree diverged at step {step}"
        );
    }
}

fn medium_rank(medium: &Option<String>) -> u8 {
    match medium.as_deref() {
        Some("DISK") => 0,
        Some("CPU_PINNED") => 1,
        None => 2,
        other => panic!("unexpected wire medium: {other:?}"),
    }
}

fn assert_removed_subsequence_and_fixed_order(
    raw_events: &[DecodedEvent],
    coal_events: &[DecodedEvent],
    max_blocks: usize,
) {
    let extract_per_medium = |events: &[DecodedEvent]| -> [Vec<u64>; 3] {
        let mut by_medium: [Vec<u64>; 3] = Default::default();
        for ev in events {
            if let DecodedEvent::Removed { hashes, medium } = ev {
                by_medium[medium_rank(medium) as usize].extend_from_slice(hashes);
            }
        }
        by_medium
    };
    // Within each full batch, every medium's flattened Removed hash sequence must match raw
    // max_blocks=1 element-for-element.
    assert_eq!(
        extract_per_medium(coal_events),
        extract_per_medium(raw_events)
    );

    // Also verify segment-by-segment (delimited by Stored or empty Removed barriers) fixed
    // Disk -> Host -> Device order and chunk bounds.
    let mut prev_rank: Option<u8> = None;
    for ev in coal_events {
        match ev {
            DecodedEvent::Stored { .. } => {
                prev_rank = None;
            }
            DecodedEvent::Removed { hashes, .. } if hashes.is_empty() => {
                prev_rank = None;
            }
            DecodedEvent::Removed { hashes, medium } => {
                assert!(
                    hashes.len() <= max_blocks,
                    "Removed chunk {} exceeded max_blocks {}",
                    hashes.len(),
                    max_blocks
                );
                let rank = medium_rank(medium);
                if let Some(prev) = prev_rank {
                    assert!(
                        rank >= prev,
                        "expected fixed Disk -> Host -> Device order within removal segment, saw rank {rank} after {prev}"
                    );
                }
                prev_rank = Some(rank);
            }
        }
    }
}

#[test]
fn random_multi_tier_removed_property_preserves_subsequence_and_tree_equivalence() {
    use std::collections::BTreeSet;
    use ts_scheduler::KvEventView;

    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };

    for trial in 0..64usize {
        // Build a valid 3-tier tree of 40 depths across Device(0), Host(1), Disk(2).
        let mut present: [BTreeSet<u64>; 3] = Default::default();
        let mut init_views = Vec::new();
        for depth in 0..40u64 {
            let h = depth + 1;
            let parent = (depth > 0).then_some(depth);
            for medium in 0..3u8 {
                init_views.push(KvEventView {
                    stored: true,
                    block_hashes: vec![h],
                    has_parent: parent.is_some(),
                    parent_block_hash: parent.unwrap_or(0),
                    token_ids: vec![(h * 2) as i32, (h * 2 + 1) as i32],
                    block_size: 2,
                    medium,
                    ..Default::default()
                });
                present[medium as usize].insert(h);
            }
        }
        let init_batch = KvEventBatch::from_events(&init_views);

        // Build a randomized multi-phase batch with interleaved 3-tier removals,
        // empty barriers, and re-stores.
        let mut mut_views = Vec::new();
        let phases = 2 + (next_u64() % 3) as usize;
        for phase in 0..phases {
            if phase % 2 == 0 {
                // Removed phase: randomly interleave removals from available blocks + empty barriers.
                let mut candidates: Vec<(u64, u8)> = Vec::new();
                for m in 0..3u8 {
                    let count = 2 + (next_u64() % 10) as usize;
                    for &h in present[m as usize].iter().rev().take(count) {
                        candidates.push((h, m));
                    }
                }
                // Deterministic Fisher-Yates shuffle to stress arbitrary cross-medium interleaving.
                for i in (1..candidates.len()).rev() {
                    let j = (next_u64() as usize) % (i + 1);
                    candidates.swap(i, j);
                }
                if next_u64() % 3 == 0 {
                    mut_views.push(KvEventView {
                        stored: false,
                        medium: (next_u64() % 3) as u8,
                        ..Default::default()
                    });
                }
                for (idx, (h, m)) in candidates.into_iter().enumerate() {
                    if idx > 0 && next_u64() % 11 == 0 {
                        mut_views.push(KvEventView {
                            stored: false,
                            medium: (next_u64() % 3) as u8,
                            ..Default::default()
                        });
                    }
                    present[m as usize].remove(&h);
                    mut_views.push(KvEventView {
                        stored: false,
                        block_hashes: vec![h],
                        medium: m,
                        ..Default::default()
                    });
                }
            } else {
                // Stored phase: re-store a valid root chain on a random tier.
                let base = 1000 + (trial as u64) * 100 + (phase as u64) * 10;
                let medium = (next_u64() % 3) as u8;
                let len = 1 + (next_u64() % 4);
                for k in 0..len {
                    let h = base + k;
                    present[medium as usize].insert(h);
                    mut_views.push(KvEventView {
                        stored: true,
                        block_hashes: vec![h],
                        has_parent: k > 0,
                        parent_block_hash: if k > 0 { h - 1 } else { 0 },
                        token_ids: vec![(h * 2) as i32, (h * 2 + 1) as i32],
                        block_size: 2,
                        medium,
                        ..Default::default()
                    });
                }
            }
        }
        let mut_batch = KvEventBatch::from_events(&mut_views);

        let (_, raw_init, _) = decode_wire_batch(&encode_batch(0.0, &init_batch, 0));
        let (_, raw_mut, _) = decode_wire_batch(&encode_batch(1.0, &mut_batch, 0));
        let mut raw_tree = ReferencePrefixTree::default();
        raw_tree.apply_batch(&raw_init);
        raw_tree.apply_batch(&raw_mut);

        for max_blocks in [2usize, 3, 7, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS] {
            let (_, coal_init, _) =
                decode_wire_batch(&encode_coalesced_batch(0.0, &init_batch, 0, max_blocks));
            let (_, coal_mut, _) =
                decode_wire_batch(&encode_coalesced_batch(1.0, &mut_batch, 0, max_blocks));
            assert_removed_subsequence_and_fixed_order(&raw_mut, &coal_mut, max_blocks);

            let mut coal_tree = ReferencePrefixTree::default();
            coal_tree.apply_batch(&coal_init);
            coal_tree.apply_batch(&coal_mut);
            assert_eq!(
                coal_tree, raw_tree,
                "trial {trial} max_blocks={max_blocks}: tree diverged"
            );
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum DecodedEvent {
    Stored {
        hashes: Vec<u64>,
        parent: Option<u64>,
        token_ids: Vec<i32>,
        block_size: i32,
        medium: Option<String>,
    },
    Removed {
        hashes: Vec<u64>,
        medium: Option<String>,
    },
}

fn decode_wire_batch(bytes: &[u8]) -> (f64, Vec<DecodedEvent>, i64) {
    let frames = [Bytes::copy_from_slice(bytes)];
    let mut dec = ts_wire::msgpack::Decoder::new(&frames);
    assert_eq!(dec.array_len().unwrap(), 3);
    let ts = dec.float().unwrap();
    let count = dec.array_len().unwrap();
    let mut events = Vec::with_capacity(count);
    for _ in 0..count {
        let fields = dec.array_len().unwrap();
        let tag = dec.str().unwrap();
        match tag {
            "BlockStored" => {
                assert_eq!(fields, 7);
                let hash_len = dec.array_len().unwrap();
                let mut hashes = Vec::with_capacity(hash_len);
                for _ in 0..hash_len {
                    hashes.push(dec.integer().unwrap().narrow::<u64>("hash").unwrap());
                }
                let parent = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.integer().unwrap().narrow::<u64>("parent").unwrap())
                };
                let tok_len = dec.array_len().unwrap();
                let mut token_ids = Vec::with_capacity(tok_len);
                for _ in 0..tok_len {
                    token_ids.push(dec.int32().unwrap());
                }
                let block_size = dec.int32().unwrap();
                assert!(dec.take_nil().unwrap(), "lora_id must be nil");
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                events.push(DecodedEvent::Stored {
                    hashes,
                    parent,
                    token_ids,
                    block_size,
                    medium,
                });
            }
            "BlockRemoved" => {
                assert_eq!(fields, 3);
                let hash_len = dec.array_len().unwrap();
                let mut hashes = Vec::with_capacity(hash_len);
                for _ in 0..hash_len {
                    hashes.push(dec.integer().unwrap().narrow::<u64>("hash").unwrap());
                }
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                events.push(DecodedEvent::Removed { hashes, medium });
            }
            other => panic!("unexpected wire event tag: {other}"),
        }
    }
    let dp_rank = dec.integer().unwrap().narrow::<i64>("dp_rank").unwrap();
    dec.finish().unwrap();
    (ts, events, dp_rank)
}

#[derive(Debug, PartialEq, Eq)]
struct TreeEntry {
    parent: Option<u64>,
    token_ids: Vec<i32>,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct ReferencePrefixTree {
    /// `(medium, block_hash) -> entry`
    blocks: std::collections::BTreeMap<(Option<String>, u64), TreeEntry>,
}

impl ReferencePrefixTree {
    fn apply_batch(&mut self, events: &[DecodedEvent]) {
        for ev in events {
            match ev {
                DecodedEvent::Stored {
                    hashes,
                    parent,
                    token_ids,
                    block_size,
                    medium,
                } => {
                    if let Some(p) = *parent {
                        assert!(
                            self.blocks.keys().any(|(_, h)| *h == p),
                            "parent block {p} missing before storing {hashes:?} on {medium:?}"
                        );
                    }
                    let bs = usize::try_from(*block_size).expect("positive block_size");
                    if hashes.len() > 1 {
                        assert_eq!(
                            hashes.len() * bs,
                            token_ids.len(),
                            "multi-block store must have exact block_size * len tokens"
                        );
                    }
                    let mut cur_parent = *parent;
                    for (idx, &hash) in hashes.iter().enumerate() {
                        let start = idx * bs;
                        let end = (start + bs).min(token_ids.len());
                        let toks = token_ids[start..end].to_vec();
                        self.blocks.insert(
                            (medium.clone(), hash),
                            TreeEntry {
                                parent: cur_parent,
                                token_ids: toks,
                            },
                        );
                        cur_parent = Some(hash);
                    }
                }
                DecodedEvent::Removed { hashes, medium } => {
                    for &hash in hashes {
                        assert!(
                            self.blocks.remove(&(medium.clone(), hash)).is_some(),
                            "removed unknown block {hash} on {medium:?}"
                        );
                    }
                }
            }
        }
    }
}

fn init_scheduler_from_python(code: &str) -> ts_scheduler::Scheduler {
    use std::{ffi::CString, sync::OnceLock};

    use pyo3::{
        prelude::*,
        types::{PyDict, PyModule},
    };
    use ts_scheduler::Scheduler;

    // Initialize Python and register the nanobind module once *before* acquiring the GIL
    // on individual test threads so parallel tests never race or ABBA-deadlock on OnceLock+GIL.
    static SCHED_MOD: OnceLock<Py<PyModule>> = OnceLock::new();
    let module = SCHED_MOD.get_or_init(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
        Python::attach(|py| ts_scheduler::python_module(py).unwrap().unbind())
    });
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals.set_item("ts", module.bind(py)).unwrap();
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
    })
}

#[test]
fn real_scheduler_kv_events_preserve_prefix_tree_equivalence() {
    use std::collections::BTreeSet;

    use ts_control::{
        output::{ForwardResult, OutputProcessor, RequestLogConfig, Role},
        request::RequestState,
    };
    use ts_scheduler::RequestSpec;

    // Tight device page pool (24 pages x 4 tokens = 96 tokens) with chunked prefill
    // (max_scheduled_tokens = 24) forces real C++ KvEventPrefixView::ApplyMutations
    // to emit multi-block stores, shared-prefix hits, branches, and capacity evictions.
    let code = r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 4
cfg.prefix_replay_tokens = 0
cfg.max_scheduled_tokens = 24
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 25
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.enable_l3_storage = False
cfg.disable_prefix_cache = False
cfg.enable_kv_cache_events = True
cfg.overlap_schedule_depth = 0
cfg.decode_input_tokens = 1
cfg.cache_groups = [ts.CacheGroupConfig(
    group_id="full_attention",
    block_granularity=4,
    total_pages=25,
    attn_kind=ts.AttnKind.Full,
)]
result = ts.Scheduler(cfg)
"#;
    let mut sched = init_scheduler_from_python(code);

    let mut processor = OutputProcessor::new(
        None,
        1,
        None,
        Role::Plain,
        false,
        RequestLogConfig {
            is_reporting_rank: false,
            include_finish_stats: false,
        },
        false,
        None,
    );

    // Deterministic LCG generating shared-prefix + branching prompts.
    let mut rng: u64 = 0x5eed_cafe_1234_5678;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };
    let shared_prefixes: Vec<Vec<i32>> = (0..4)
        .map(|p| (0..12).map(|i| 1000 + p * 100 + i).collect())
        .collect();

    let mut pending_specs = Vec::new();
    for req_idx in 0..32usize {
        let mut tokens = Vec::new();
        let choice = (next_u64() % 5) as usize;
        if choice < shared_prefixes.len() {
            let prefix_len = 4 * (1 + (next_u64() % 3) as usize);
            tokens.extend_from_slice(&shared_prefixes[choice][..prefix_len]);
        }
        let extra = 8 + (next_u64() % 24) as usize;
        for _ in 0..extra {
            tokens.push((2000 + (next_u64() % 5000)) as i32);
        }
        let max_new = 1 + (next_u64() % 4) as i32;
        let rid = format!("req-{req_idx:04}");
        let mut state = RequestState::new(
            tokens.clone(),
            i64::from(max_new),
            BTreeSet::new(),
            true,
            None,
            false,
        );
        processor.assign_admission(&mut state);
        processor.register(rid.clone(), state, &ts_wire::SamplingParams::default());
        pending_specs.push(RequestSpec {
            admission_id: 0,
            request_id: rid,
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: Vec::new(),
            peer_holder: String::new(),
            tokens,
            max_new_tokens: max_new,
            max_cached_prefix_tokens: i32::MAX,
        });
    }

    let mut tree_raw = ReferencePrefixTree::default();
    let mut tree_c128 = ReferencePrefixTree::default();
    let mut tree_c3 = ReferencePrefixTree::default();
    let mut total_raw_events = 0usize;
    let mut total_c128_events = 0usize;
    let mut total_stores = 0usize;
    let mut total_removes = 0usize;
    let mut max_store_blocks = 0usize;
    let mut max_remove_blocks = 0usize;

    let mut cursor = 0usize;
    let mut round = 0usize;
    while cursor < pending_specs.len() || round < 200 {
        if cursor < pending_specs.len() && round % 2 == 0 {
            let take = (1 + (next_u64() % 3) as usize).min(pending_specs.len() - cursor);
            sched
                .submit_requests(&pending_specs[cursor..cursor + take])
                .unwrap();
            cursor += take;
        }
        let plan = sched.next_execution_plan(true, false);
        let mut batches = plan.forward_batches();
        if batches.is_empty() {
            drop(plan);
            let kv = sched.drain_kv_events();
            if !kv.is_empty() {
                let (_, raw_evs, _) = decode_wire_batch(&encode_batch(round as f64, &kv, 0));
                let (_, c128_evs, _) = decode_wire_batch(&encode_coalesced_batch(
                    round as f64,
                    &kv,
                    0,
                    DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
                ));
                let (_, c3_evs, _) =
                    decode_wire_batch(&encode_coalesced_batch(round as f64, &kv, 0, 3));
                tree_raw.apply_batch(&raw_evs);
                tree_c128.apply_batch(&c128_evs);
                tree_c3.apply_batch(&c3_evs);
                assert_eq!(tree_c128, tree_raw);
                assert_eq!(tree_c3, tree_raw);
            }
            if cursor >= pending_specs.len() {
                break;
            }
            round += 1;
            continue;
        }
        let batch = batches.pop().unwrap();
        let n = batch.request_ids.len();
        let out = ForwardResult {
            output_tokens: vec![42; n],
            output_lengths: vec![1; n],
            ..ForwardResult::default()
        };
        let committed = processor.commit(&batch, None, &out).unwrap();
        sched.advance(&committed.events).unwrap();
        drop(plan);

        let kv = sched.drain_kv_events();
        if !kv.is_empty() {
            let raw_bytes = encode_batch(round as f64, &kv, 0);
            let c128_bytes =
                encode_coalesced_batch(round as f64, &kv, 0, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS);
            let c3_bytes = encode_coalesced_batch(round as f64, &kv, 0, 3);
            let (_, raw_evs, _) = decode_wire_batch(&raw_bytes);
            let (_, c128_evs, _) = decode_wire_batch(&c128_bytes);
            let (_, c3_evs, _) = decode_wire_batch(&c3_bytes);

            total_raw_events += raw_evs.len();
            total_c128_events += c128_evs.len();
            for ev in &c128_evs {
                match ev {
                    DecodedEvent::Stored { hashes, .. } => {
                        total_stores += hashes.len();
                        max_store_blocks = max_store_blocks.max(hashes.len());
                    }
                    DecodedEvent::Removed { hashes, .. } => {
                        total_removes += hashes.len();
                        max_remove_blocks = max_remove_blocks.max(hashes.len());
                    }
                }
            }

            tree_raw.apply_batch(&raw_evs);
            tree_c128.apply_batch(&c128_evs);
            tree_c3.apply_batch(&c3_evs);
            assert_eq!(
                tree_c128, tree_raw,
                "round {round}: max_blocks=128 diverged from raw prefix tree"
            );
            assert_eq!(
                tree_c3, tree_raw,
                "round {round}: max_blocks=3 diverged from raw prefix tree"
            );
        }
        round += 1;
    }

    assert!(
        total_stores >= 40 && total_removes >= 20,
        "expected both real stores and evictions, got stores={total_stores}, removes={total_removes}"
    );
    assert!(
        total_c128_events < total_raw_events,
        "expected real scheduler events to coalesce: c128={total_c128_events} raw={total_raw_events}"
    );
    assert!(
        max_store_blocks > 1 && max_remove_blocks > 1,
        "expected multi-block stores and removals: max_store={max_store_blocks} max_remove={max_remove_blocks}"
    );
}

#[test]
fn real_scheduler_l2_kv_events_preserve_prefix_tree_equivalence() {
    use std::collections::BTreeSet;

    use ts_control::{
        output::{ForwardResult, OutputProcessor, RequestLogConfig, Role},
        request::RequestState,
    };
    use ts_scheduler::{CacheEvent, CacheEventKind, CacheOpKind, RequestSpec, StorageRound};

    // Tight Device (16 pages) + Host L2 (10 pages, WriteBack) pools force real C++
    // KvEventPrefixView::ApplyMutations to emit interleaved Device + Host Stores and Removals.
    let code = r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 4
cfg.prefix_replay_tokens = 0
cfg.max_scheduled_tokens = 24
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 16
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = False
cfg.num_host_pages = 10
cfg.host_group_packing = [1]
cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
cfg.enable_l3_storage = False
cfg.disable_prefix_cache = False
cfg.enable_kv_cache_events = True
cfg.overlap_schedule_depth = 0
cfg.decode_input_tokens = 1
cfg.cache_groups = [ts.CacheGroupConfig(
    group_id="full_attention",
    block_granularity=4,
    total_pages=16,
    attn_kind=ts.AttnKind.Full,
)]
result = ts.Scheduler(cfg)
"#;
    let mut sched = init_scheduler_from_python(code);

    let mut processor = OutputProcessor::new(
        None,
        1,
        None,
        Role::Plain,
        false,
        RequestLogConfig {
            is_reporting_rank: false,
            include_finish_stats: false,
        },
        false,
        None,
    );

    let mut rng: u64 = 0x1234_5678_9abc_def0;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng
    };
    let shared_prefixes: Vec<Vec<i32>> = (0..4)
        .map(|p| (0..12).map(|i| 3000 + p * 100 + i).collect())
        .collect();

    let mut pending_specs = Vec::new();
    for req_idx in 0..48usize {
        let mut tokens = Vec::new();
        let choice = (next_u64() % 5) as usize;
        if choice < shared_prefixes.len() {
            let prefix_len = 4 * (1 + (next_u64() % 3) as usize);
            tokens.extend_from_slice(&shared_prefixes[choice][..prefix_len]);
        }
        let extra = 8 + (next_u64() % 20) as usize;
        for _ in 0..extra {
            tokens.push((5000 + (next_u64() % 8000)) as i32);
        }
        let max_new = 1 + (next_u64() % 3) as i32;
        let rid = format!("l2-req-{req_idx:04}");
        let mut state = RequestState::new(
            tokens.clone(),
            i64::from(max_new),
            BTreeSet::new(),
            true,
            None,
            false,
        );
        processor.assign_admission(&mut state);
        processor.register(rid.clone(), state, &ts_wire::SamplingParams::default());
        pending_specs.push(RequestSpec {
            admission_id: 0,
            request_id: rid,
            session_id: String::new(),
            cache_group_id: String::new(),
            shared_prefix_tokens: Vec::new(),
            peer_holder: String::new(),
            tokens,
            max_new_tokens: max_new,
            max_cached_prefix_tokens: i32::MAX,
        });
    }

    let mut tree_raw = ReferencePrefixTree::default();
    let mut tree_c128 = ReferencePrefixTree::default();
    let mut tree_c3 = ReferencePrefixTree::default();
    let mut dev_removes = 0usize;
    let mut host_stores = 0usize;
    let mut host_removes = 0usize;
    let mut pending_acks: Vec<CacheEvent> = Vec::new();

    let mut cursor = 0usize;
    let mut round = 0usize;
    while cursor < pending_specs.len() || !pending_acks.is_empty() || round < 320 {
        if !pending_acks.is_empty() {
            let acks = std::mem::take(&mut pending_acks);
            sched.advance_head(&StorageRound::default(), &acks).unwrap();
        }
        if cursor < pending_specs.len() && round % 2 == 0 {
            let take = (1 + (next_u64() % 2) as usize).min(pending_specs.len() - cursor);
            sched
                .submit_requests(&pending_specs[cursor..cursor + take])
                .unwrap();
            cursor += take;
        }
        let plan = sched.next_execution_plan(true, false);
        pending_acks.extend(plan.cache_ops().into_iter().map(|op| CacheEvent {
            kind: match op.kind {
                CacheOpKind::WriteBack => CacheEventKind::WriteBackDone,
                CacheOpKind::LoadBack => CacheEventKind::LoadBackDone,
                CacheOpKind::SnapshotStore => CacheEventKind::SnapshotDone,
                CacheOpKind::SnapshotRestore => CacheEventKind::RestoreDone,
                _ => unreachable!("unexpected cache op kind in L2 kv_events test"),
            },
            op_id: op.op_id,
        }));
        let mut batches = plan.forward_batches();
        let had_batch = !batches.is_empty();
        if had_batch {
            let batch = batches.pop().unwrap();
            let n = batch.request_ids.len();
            let out = ForwardResult {
                output_tokens: vec![42; n],
                output_lengths: vec![1; n],
                ..ForwardResult::default()
            };
            let committed = processor.commit(&batch, None, &out).unwrap();
            sched.advance(&committed.events).unwrap();
        }
        drop(plan);

        let kv = sched.drain_kv_events();
        if !kv.is_empty() {
            let (_, raw_evs, _) = decode_wire_batch(&encode_batch(round as f64, &kv, 0));
            let (_, c128_evs, _) = decode_wire_batch(&encode_coalesced_batch(
                round as f64,
                &kv,
                0,
                DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
            ));
            let (_, c3_evs, _) =
                decode_wire_batch(&encode_coalesced_batch(round as f64, &kv, 0, 3));

            assert_removed_subsequence_and_fixed_order(
                &raw_evs,
                &c128_evs,
                DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
            );
            assert_removed_subsequence_and_fixed_order(&raw_evs, &c3_evs, 3);

            for ev in &c128_evs {
                match ev {
                    DecodedEvent::Stored { hashes, medium, .. }
                        if medium.as_deref() == Some("CPU_PINNED") =>
                    {
                        host_stores += hashes.len();
                    }
                    DecodedEvent::Removed { hashes, medium }
                        if medium.as_deref() == Some("CPU_PINNED") =>
                    {
                        host_removes += hashes.len();
                    }
                    DecodedEvent::Removed { hashes, medium } if medium.is_none() => {
                        dev_removes += hashes.len();
                    }
                    _ => {}
                }
            }

            tree_raw.apply_batch(&raw_evs);
            tree_c128.apply_batch(&c128_evs);
            tree_c3.apply_batch(&c3_evs);
            assert_eq!(tree_c128, tree_raw, "L2 round {round}: c128 diverged");
            assert_eq!(tree_c3, tree_raw, "L2 round {round}: c3 diverged");
        }
        if cursor >= pending_specs.len() && pending_acks.is_empty() && !had_batch && kv.is_empty() {
            break;
        }
        round += 1;
    }

    assert!(
        dev_removes >= 10 && host_stores >= 10 && host_removes >= 5,
        "expected real multi-tier Device+Host stores and evictions, got dev_removes={dev_removes}, host_stores={host_stores}, host_removes={host_removes}"
    );
}

#[test]
#[ignore = "explicit KV event encode and cold-admission microbenchmark"]
fn benchmark_kv_events_pipeline() {
    use std::{ffi::CString, sync::Once, time::Instant};

    use pyo3::{prelude::*, types::PyDict};
    use ts_scheduler::{RequestSpec, Scheduler};

    // 1. Disconnected 128 x 1-block stores (worst case for naive coalescing).
    let disconnected_views: Vec<KvEventView> = (0..128u64)
        .map(|i| KvEventView {
            stored: true,
            block_hashes: vec![0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i + 1)],
            has_parent: true,
            parent_block_hash: 0xbf58_476d_1ce4_e5b9u64.wrapping_mul(i + 1),
            token_ids: (0..64)
                .map(|t| (1000 + (i as i32) * 64 + t) % 120_000)
                .collect(),
            block_size: 64,
            medium: 0,
            ..Default::default()
        })
        .collect();
    let disconnected_batch = KvEventBatch::from_events(&disconnected_views);

    // 2. Depth-interleaved 64 requests x 512 blocks (32,768 blocks, 64 tok/blk = 2.1M tokens).
    let mut chain_views = Vec::with_capacity(64 * 512);
    for depth in 0..512u64 {
        for req in 0..64u64 {
            let hash = (req + 1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(depth.wrapping_mul(0x517c_c1b7_2722_0a95));
            let parent = if depth == 0 {
                0
            } else {
                (req + 1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((depth - 1).wrapping_mul(0x517c_c1b7_2722_0a95))
            };
            chain_views.push(KvEventView {
                stored: true,
                block_hashes: vec![hash],
                has_parent: depth > 0,
                parent_block_hash: parent,
                token_ids: (0..64)
                    .map(|t| (((depth * 64 + t) % 100_000) + 256) as i32)
                    .collect(),
                block_size: 64,
                medium: 0,
                ..Default::default()
            });
        }
    }
    let chain_batch = KvEventBatch::from_events(&chain_views);

    // 3. Mixed multi-tier removals (8,192) + depth-interleaved stores (8,192).
    let mut mixed_views = Vec::with_capacity(16_384);
    for i in 0..8_192u64 {
        mixed_views.push(KvEventView {
            stored: false,
            block_hashes: vec![0xa076_1d64_78bd_642fu64.wrapping_mul(i + 1)],
            medium: if i < 4096 { 1 } else { 0 },
            ..Default::default()
        });
    }
    mixed_views.extend(chain_views.iter().take(8_192).cloned());
    let mixed_batch = KvEventBatch::from_events(&mixed_views);

    // Warmup & time encode_batch and encode_coalesced_batch.
    let time_fn = |iters: usize, f: &mut dyn FnMut() -> usize| -> (f64, usize) {
        let mut bytes = 0;
        for _ in 0..2 {
            bytes = f();
        }
        let start = Instant::now();
        for _ in 0..iters {
            bytes = std::hint::black_box(f());
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        (ms, bytes)
    };

    let (disc_raw_ms, disc_raw_b) =
        time_fn(500, &mut || encode_batch(1.0, &disconnected_batch, 0).len());
    let (disc_coal_ms, disc_coal_b) = time_fn(500, &mut || {
        encode_coalesced_batch(
            1.0,
            &disconnected_batch,
            0,
            DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
        )
        .len()
    });
    let (chain_raw_ms, chain_raw_b) = time_fn(10, &mut || encode_batch(1.0, &chain_batch, 0).len());
    let (chain_coal_ms, chain_coal_b) = time_fn(10, &mut || {
        encode_coalesced_batch(1.0, &chain_batch, 0, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS).len()
    });
    let (mixed_coal_ms, mixed_coal_b) = time_fn(20, &mut || {
        encode_coalesced_batch(1.0, &mixed_batch, 0, DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS).len()
    });

    // 4. Cold-start first-chunk admission + drain (64 x 131K prompt, page=64, 0% hit, chunk=16K).
    static START_PY: Once = Once::new();
    START_PY.call_once(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
    });
    let make_sched = || {
        let code = r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 64
cfg.prefix_replay_tokens = 0
cfg.max_scheduled_tokens = 16384
cfg.max_batch_size = 64
cfg.max_resident_requests = 64
cfg.num_device_pages = 64 * 2060 + 1
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.enable_l3_storage = False
cfg.disable_prefix_cache = False
cfg.enable_kv_cache_events = True
cfg.overlap_schedule_depth = 0
cfg.decode_input_tokens = 1
cfg.cache_groups = [ts.CacheGroupConfig(
    group_id="full_attention",
    block_granularity=64,
    total_pages=64 * 2060 + 1,
    attn_kind=ts.AttnKind.Full,
)]
result = ts.Scheduler(cfg)
"#;
        Python::attach(|py| {
            let globals = PyDict::new(py);
            let module = ts_scheduler::python_module(py).unwrap();
            globals.set_item("ts", module).unwrap();
            py.run(&CString::new(code).unwrap(), Some(&globals), None)
                .unwrap();
            Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
        })
    };
    let mut cold_plan_ms_samples = Vec::new();
    let mut cold_drain_ms_samples = Vec::new();
    for iter in 0..4 {
        let mut sched = make_sched();
        let specs: Vec<RequestSpec> = (0..16usize)
            .map(|r| {
                let mut tokens: Vec<i32> = (0..131_072).map(|p| p % 100_000 + 256).collect();
                tokens[0] = 200_000 + r as i32;
                RequestSpec {
                    admission_id: 0,
                    request_id: format!("cold-{r}"),
                    session_id: String::new(),
                    cache_group_id: String::new(),
                    shared_prefix_tokens: Vec::new(),
                    peer_holder: String::new(),
                    tokens,
                    max_new_tokens: 2,
                    max_cached_prefix_tokens: i32::MAX,
                }
            })
            .collect();
        sched.submit_requests(&specs).unwrap();
        let t0 = Instant::now();
        let plan = sched.next_execution_plan(true, false);
        let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let drained = sched.drain_kv_events();
        let drain_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(drained.is_empty());
        drop(plan);
        if iter > 0 {
            cold_plan_ms_samples.push(plan_ms);
            cold_drain_ms_samples.push(drain_ms);
        }
    }
    cold_plan_ms_samples.sort_by(|a, b| a.total_cmp(b));
    cold_drain_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let cold_plan_med = cold_plan_ms_samples[cold_plan_ms_samples.len() / 2];
    let cold_drain_med = cold_drain_ms_samples[cold_drain_ms_samples.len() / 2];

    println!("BENCH disconnected_128x1_raw_ms={disc_raw_ms:.4} bytes={disc_raw_b}");
    println!("BENCH disconnected_128x1_coal_ms={disc_coal_ms:.4} bytes={disc_coal_b}");
    println!("BENCH chains_64x512_raw_ms={chain_raw_ms:.4} bytes={chain_raw_b}");
    println!("BENCH chains_64x512_coal_ms={chain_coal_ms:.4} bytes={chain_coal_b}");
    println!("BENCH mixed_16k_coal_ms={mixed_coal_ms:.4} bytes={mixed_coal_b}");
    println!(
        "BENCH cold_first_chunk_16x128k_plan_ms={cold_plan_med:.4} drain_ms={cold_drain_med:.4}"
    );
}

#[test]
fn real_scheduler_per_group_hybrid_events_encode_coalesce_and_replay_cleanly() {
    use ts_scheduler::{ForwardEvent, ForwardEventKind, RequestSpec};

    #[derive(Debug, PartialEq, Eq)]
    struct DecodedWireEvent {
        slots: usize,
        tag: String,
        hashes: Vec<u64>,
        parent: Option<u64>,
        token_count: usize,
        block_size: i32,
        medium: Option<String>,
        group_idx: Option<u32>,
        spec_kind: Option<String>,
        sliding_window: Option<u32>,
    }

    let decode_any = |payload: &[u8]| -> Vec<DecodedWireEvent> {
        let frames = [Bytes::copy_from_slice(payload)];
        let mut dec = ts_wire::msgpack::Decoder::new(&frames);
        assert_eq!(dec.array_len().unwrap(), 3);
        let _ts = dec.float().unwrap();
        let n = dec.array_len().unwrap();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let slots = dec.array_len().unwrap();
            let tag = dec.str().unwrap().to_owned();
            let nh = dec.array_len().unwrap();
            let mut hashes = Vec::with_capacity(nh);
            for _ in 0..nh {
                hashes.push(dec.integer().unwrap().narrow::<u64>("hash").unwrap());
            }
            if tag == "BlockStored" {
                assert!(
                    slots == 7 || slots == 12,
                    "unexpected BlockStored slot count {slots}"
                );
                let parent = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.integer().unwrap().narrow::<u64>("parent").unwrap())
                };
                let nt = dec.array_len().unwrap();
                for _ in 0..nt {
                    let _ = dec.int32().unwrap();
                }
                let block_size = dec.int32().unwrap();
                assert!(dec.take_nil().unwrap(), "lora_id must be nil");
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                let (group_idx, spec_kind, sliding_window) = if slots == 12 {
                    assert!(dec.take_nil().unwrap(), "lora_name must be nil");
                    assert!(dec.take_nil().unwrap(), "extra_keys must be nil");
                    let g = dec.integer().unwrap().narrow::<u32>("group_idx").unwrap();
                    let kind = Some(dec.str().unwrap().to_owned());
                    let win = if dec.take_nil().unwrap() {
                        None
                    } else {
                        Some(dec.integer().unwrap().narrow::<u32>("window").unwrap())
                    };
                    (Some(g), kind, win)
                } else {
                    (None, None, None)
                };
                out.push(DecodedWireEvent {
                    slots,
                    tag,
                    hashes,
                    parent,
                    token_count: nt,
                    block_size,
                    medium,
                    group_idx,
                    spec_kind,
                    sliding_window,
                });
            } else {
                assert_eq!(tag, "BlockRemoved");
                assert!(
                    slots == 3 || slots == 4,
                    "unexpected BlockRemoved slot count {slots}"
                );
                let medium = if dec.take_nil().unwrap() {
                    None
                } else {
                    Some(dec.str().unwrap().to_owned())
                };
                let group_idx = if slots == 4 {
                    Some(dec.integer().unwrap().narrow::<u32>("group_idx").unwrap())
                } else {
                    None
                };
                out.push(DecodedWireEvent {
                    slots,
                    tag,
                    hashes,
                    parent: None,
                    token_count: 0,
                    block_size: 0,
                    medium,
                    group_idx,
                    spec_kind: None,
                    sliding_window: None,
                });
            }
        }
        let _dp = dec.int32().unwrap();
        dec.finish().unwrap();
        out
    };

    let run_one_prompt = |sched: &mut ts_scheduler::Scheduler, tokens: Vec<i32>| -> KvEventBatch {
        sched
            .submit_requests(&[RequestSpec {
                request_id: "req-1".to_owned(),
                admission_id: 1,
                session_id: String::new(),
                cache_group_id: String::new(),
                shared_prefix_tokens: Vec::new(),
                peer_holder: String::new(),
                tokens,
                max_new_tokens: 1,
                max_cached_prefix_tokens: i32::MAX,
            }])
            .unwrap();
        let _plan = sched.next_execution_plan(true, false);
        sched
            .advance(&[
                ForwardEvent {
                    kind: ForwardEventKind::ExtendResult,
                    request_id: "req-1".to_owned(),
                    tokens: vec![999],
                    spec_candidate_ids: Vec::new(),
                    reserve_num_tokens: 0,
                    bootstrap_token: -1,
                },
                ForwardEvent {
                    kind: ForwardEventKind::Finish,
                    request_id: "req-1".to_owned(),
                    tokens: Vec::new(),
                    spec_candidate_ids: Vec::new(),
                    reserve_num_tokens: 0,
                    bootstrap_token: -1,
                },
            ])
            .unwrap();
        sched.drain_kv_events()
    };

    let prompt: Vec<i32> = (1..=16).collect(); // 4 pages of 4 tokens

    // 1. Plain Full model with per_group_events=True keeps flat 7-slot/3-slot wire layout.
    let mut plain = init_scheduler_from_python(
        r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 4
cfg.max_scheduled_tokens = 32
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 33
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.enable_kv_cache_events = True
cfg.per_group_events = True
cfg.cache_groups = [ts.CacheGroupConfig(
    group_id="full_attention", block_granularity=4, total_pages=33, attn_kind=ts.AttnKind.Full)]
result = ts.Scheduler(cfg)
"#,
    );
    let plain_batch = run_one_prompt(&mut plain, prompt.clone());
    assert!(!plain_batch.columns().has_groups());
    let plain_wire = decode_any(&encode_coalesced_batch(
        1.0,
        &plain_batch,
        0,
        DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
    ));
    assert_eq!(plain_wire.len(), 1);
    assert_eq!(plain_wire[0].slots, 7);
    assert_eq!(plain_wire[0].hashes.len(), 4);
    assert_eq!(plain_wire[0].group_idx, None);

    // 2. Full + State + SWA with per_group_events=False keeps flat 7-slot Dynamo layout.
    let mut hybrid_flat = init_scheduler_from_python(
        r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 4
cfg.max_scheduled_tokens = 32
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 33
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.enable_kv_cache_events = True
cfg.per_group_events = False
cfg.cache_groups = [
    ts.CacheGroupConfig(group_id="full_attention", block_granularity=4, total_pages=33, attn_kind=ts.AttnKind.Full),
    ts.CacheGroupConfig(group_id="linear_attention", block_granularity=0, total_pages=33, attn_kind=ts.AttnKind.State),
    ts.CacheGroupConfig(group_id="sliding_attention", block_granularity=4, total_pages=33, attn_kind=ts.AttnKind.SlidingWindow, sliding_window_tokens=8),
]
result = ts.Scheduler(cfg)
"#,
    );
    let flat_batch = run_one_prompt(&mut hybrid_flat, prompt.clone());
    assert!(!flat_batch.columns().has_groups());
    let flat_wire = decode_any(&encode_coalesced_batch(
        1.0,
        &flat_batch,
        0,
        DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
    ));
    assert_eq!(flat_wire.len(), 1);
    assert_eq!(flat_wire[0].slots, 7);
    assert_eq!(flat_wire[0].hashes.len(), 4);

    // 3. Full + State + SWA with per_group_events=True emits coalesced 12-slot/4-slot per-group events
    //    and survives ZMQ PUB + Replay round-trip byte-identically.
    let mut hybrid_grouped = init_scheduler_from_python(
        r#"
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.Fused
cfg.prefix_granularity = 4
cfg.max_scheduled_tokens = 32
cfg.max_batch_size = 4
cfg.max_resident_requests = 4
cfg.num_device_pages = 33
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.enable_kv_cache_events = True
cfg.per_group_events = True
cfg.cache_groups = [
    ts.CacheGroupConfig(group_id="full_attention", block_granularity=4, total_pages=33, attn_kind=ts.AttnKind.Full),
    ts.CacheGroupConfig(group_id="linear_attention", block_granularity=0, total_pages=33, attn_kind=ts.AttnKind.State),
    ts.CacheGroupConfig(group_id="sliding_attention", block_granularity=4, total_pages=33, attn_kind=ts.AttnKind.SlidingWindow, sliding_window_tokens=8),
]
result = ts.Scheduler(cfg)
"#,
    );
    let grouped_store_batch = run_one_prompt(&mut hybrid_grouped, prompt);
    assert!(grouped_store_batch.columns().has_groups());
    let grouped_wire = decode_any(&encode_coalesced_batch(
        2.0,
        &grouped_store_batch,
        0,
        DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
    ));
    // Coalesced into 3 wire events: Full(4 blocks), SWA(2 window blocks), Mamba(1 checkpoint).
    assert_eq!(grouped_wire.len(), 3);
    assert_eq!(grouped_wire[0].slots, 12);
    assert_eq!(grouped_wire[0].group_idx, Some(0));
    assert_eq!(grouped_wire[0].spec_kind.as_deref(), Some("full_attention"));
    assert_eq!(grouped_wire[0].sliding_window, None);
    assert_eq!(grouped_wire[0].hashes.len(), 4);
    assert_eq!(grouped_wire[0].token_count, 16);

    assert_eq!(grouped_wire[1].slots, 12);
    assert_eq!(grouped_wire[1].group_idx, Some(2));
    assert_eq!(grouped_wire[1].spec_kind.as_deref(), Some("sliding_window"));
    assert_eq!(grouped_wire[1].sliding_window, Some(8));
    assert_eq!(grouped_wire[1].hashes.len(), 2);
    assert_eq!(grouped_wire[1].token_count, 8);

    assert_eq!(grouped_wire[2].slots, 12);
    assert_eq!(grouped_wire[2].group_idx, Some(1));
    assert_eq!(grouped_wire[2].spec_kind.as_deref(), Some("mamba"));
    assert_eq!(grouped_wire[2].sliding_window, None);
    assert_eq!(grouped_wire[2].hashes.len(), 1);
    assert_eq!(grouped_wire[2].token_count, 4);

    assert!(hybrid_grouped.clear_cache());
    let grouped_rm_batch = hybrid_grouped.drain_kv_events();
    let rm_wire = decode_any(&encode_coalesced_batch(
        3.0,
        &grouped_rm_batch,
        0,
        DEFAULT_KV_EVENT_COALESCE_MAX_BLOCKS,
    ));
    assert_eq!(rm_wire.len(), 3);
    for ev in &rm_wire {
        assert_eq!(ev.tag, "BlockRemoved");
        assert_eq!(ev.slots, 4);
        assert!(ev.group_idx.is_some());
    }

    // ZMQ PUB + Replay round-trip for grouped events.
    let (port, replay_port) = (free_port(), free_port());
    let publisher = KvEventPublisher::start(
        &KvEventsConfig {
            endpoint: format!("tcp://*:{port}"),
            replay_endpoint: Some(format!("tcp://*:{replay_port}")),
            buffer_steps: 8,
            max_queue_size: 32,
            topic: "kv-hybrid".to_owned(),
            per_group_events: true,
        },
        0,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut subscriber = SubSocket::new();
    runtime.block_on(async {
        subscriber
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        subscriber.subscribe("").await.unwrap();
    });
    let live_frames = loop {
        publisher.publish(KvEventBatch::from_events(&grouped_fixture_batch()));
        if let Ok(Ok(msg)) = runtime.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), subscriber.recv()).await
        }) {
            break msg.into_vec();
        }
    };
    let live_seq = u64::from_be_bytes(live_frames[1].as_ref().try_into().unwrap());
    let replayed_payload = runtime.block_on(async {
        let mut client = DealerSocket::new();
        client
            .connect(&format!("tcp://127.0.0.1:{replay_port}"))
            .await
            .unwrap();
        let mut req = ZmqMessage::from(Bytes::new());
        req.push_back(Bytes::copy_from_slice(&live_seq.to_be_bytes()));
        client.send(req).await.unwrap();
        let frames = client.recv().await.unwrap().into_vec();
        assert_eq!(
            u64::from_be_bytes(frames[1].as_ref().try_into().unwrap()),
            live_seq
        );
        frames[2].clone()
    });
    assert_eq!(live_frames[2], replayed_payload);
    let decoded_replayed = decode_any(&replayed_payload);
    assert_eq!(decoded_replayed.len(), 5);
    assert_eq!(decoded_replayed[0].slots, 12);
    assert_eq!(decoded_replayed[1].sliding_window, Some(128));
    assert_eq!(decoded_replayed[2].spec_kind.as_deref(), Some("mamba"));
    // Coalescer preserves first-seen group removal order (g=0 then g=2).
    assert_eq!(decoded_replayed[3].slots, 4);
    assert_eq!(decoded_replayed[3].medium, None);
    assert_eq!(decoded_replayed[3].group_idx, Some(0));
    assert_eq!(decoded_replayed[4].slots, 4);
    assert_eq!(decoded_replayed[4].medium.as_deref(), Some("CPU_PINNED"));
    assert_eq!(decoded_replayed[4].group_idx, Some(2));
}

#[test]
#[should_panic(expected = "unknown KV event medium")]
fn batching_rejects_invalid_medium_discriminant_in_rust() {
    let _ = KvEventBatch::from_events(&[KvEventView {
        stored: false,
        block_hashes: vec![1],
        medium: 3,
        ..Default::default()
    }]);
}

#[test]
#[should_panic(expected = "unknown KV event spec_kind")]
fn batching_rejects_invalid_spec_kind_discriminant_in_rust() {
    let _ = KvEventBatch::from_events(&[KvEventView {
        stored: true,
        block_hashes: vec![1],
        token_ids: vec![1, 2],
        block_size: 2,
        medium: 0,
        has_group: true,
        group_idx: 0,
        spec_kind: 6,
        sliding_window: 0,
        ..Default::default()
    }]);
}
