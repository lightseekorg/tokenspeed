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
        },
        KvEventView {
            stored: true,
            block_hashes: vec![u64::MAX],
            has_parent: false,
            parent_block_hash: 0,
            token_ids: vec![9, 10, 11, 12],
            block_size: 4,
            medium: 0,
        },
        KvEventView {
            stored: false,
            block_hashes: vec![11, 3],
            has_parent: false,
            parent_block_hash: 0,
            token_ids: Vec::new(),
            block_size: 0,
            medium: 0,
        },
        KvEventView {
            stored: true,
            block_hashes: vec![13],
            has_parent: true,
            parent_block_hash: 11,
            token_ids: vec![5, 6, 7, 8],
            block_size: 4,
            medium: 1,
        },
        KvEventView {
            stored: false,
            block_hashes: vec![13],
            has_parent: false,
            parent_block_hash: 0,
            token_ids: Vec::new(),
            block_size: 0,
            medium: 1,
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

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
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

#[test]
fn real_scheduler_kv_events_preserve_prefix_tree_equivalence() {
    use std::{collections::BTreeSet, ffi::CString, sync::Once};

    use pyo3::{prelude::*, types::PyDict};
    use ts_control::{
        output::{FinishLog, ForwardResult, OutputProcessor, Role},
        request::RequestState,
    };
    use ts_scheduler::{RequestSpec, Scheduler};

    static START_PY: Once = Once::new();
    START_PY.call_once(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
    });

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
    let mut sched = Python::attach(|py| {
        let globals = PyDict::new(py);
        let module = ts_scheduler::python_module(py).unwrap();
        globals.set_item("ts", module).unwrap();
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
    });

    let mut processor = OutputProcessor::new(
        None,
        1,
        None,
        Role::Plain,
        false,
        FinishLog {
            enabled: false,
            request_stats: false,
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
        processor.register(rid.clone(), state);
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
            imported_ready: false,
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
