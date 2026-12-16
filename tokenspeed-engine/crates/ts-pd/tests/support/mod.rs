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

//! Shared real-peer fixtures for CPU lifecycle and hardware transfer tests.

#![allow(dead_code)]

use std::{
    collections::BTreeMap,
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use serde_json::{json, Value};
use ts_collective::{Group, Listener, Mesh};
use ts_pd::{
    layout::{contract::Contract, manifest::BlockTable},
    BatchRows, BootstrapInfo, BootstrapServer, DecodeConfig, DecodePeer, Layerwise, PdEvent,
    PeerConfig, PrefillConfig, PrefillLayout, PrefillPeer, Registry, TransferPeer,
};

pub(crate) const BYTES: usize = 4096;

/// Where each plane's pages 1-3 sit in an arena: page 0 is the null page,
/// which no transfer touches.
pub(crate) const PAGES: [std::ops::Range<usize>; 2] = [512..2048, 2560..4096];

/// The test cache's contract: one 16-token-block group of three pages and
/// the null page, a 512-byte field per plane; with the fields' landing
/// addresses for an arena at `base`.
pub(crate) fn layout(base: Option<u64>) -> String {
    let addresses = base.map_or(
        Value::Null,
        |base| json!({"layer.0.kv": base, "layer.1.kv": base + 2048}),
    );
    json!({
        "plan": {
            "prefix_granularity": 16,
            "lcm_block_bytes": 1024,
            "num_lcm_blocks": 3,
            "groups": [{"group_id": "history", "cache_blocks_per_lcm_block": 1, "page_count": 4}],
            "planes": [
                {"plane_id": "p0", "bytes_per_lcm_block": 512, "arena_offset_bytes": 0},
                {"plane_id": "p1", "bytes_per_lcm_block": 512, "arena_offset_bytes": 2048}
            ],
            "fields": [
                {"group_id": "history", "field_id": "layer.0.kv", "plane_id": "p0",
                 "shape": [256], "dtype": "bfloat16", "field_offset_bytes": 0,
                 "page_stride_bytes": 512},
                {"group_id": "history", "field_id": "layer.1.kv", "plane_id": "p1",
                 "shape": [256], "dtype": "bfloat16", "field_offset_bytes": 0,
                 "page_stride_bytes": 512}
            ],
            "resident_block_bytes": null
        },
        "group_specs": [{"group_id": "history", "attn_kind": "full_history", "rows_per_page": 16,
                         "entry_stride_tokens": 1, "sliding_window_tokens": null,
                         "replayable": false, "transfer_policy": "full_suffix", "shard_count": 1}],
        "transfer_schema": {"fields": []},
        "field_addresses": addresses
    })
    .to_string()
}

pub(crate) const FIELDS: [&str; 2] = ["layer.0.kv", "layer.1.kv"];

/// The prompt every test request carries: three blocks.
pub(crate) const PROMPT: i32 = 48;

pub(crate) fn tables() -> ts_pd::layout::manifest::BlockTables {
    BTreeMap::from([(
        "history".to_owned(),
        BlockTable::from_rows(&[vec![1, 2, 3]], 3),
    )])
}

/// A Decode plan's remote prefill: `rid`'s three pages admitted at slot 3.
pub(crate) fn admission(rid: &str) -> BatchRows {
    BatchRows {
        request_ids: vec![rid.to_owned()],
        request_pool_indices: vec![3],
        input_lengths: vec![PROMPT],
        prefill_lengths: vec![PROMPT],
        extend_prefix_lens: vec![0],
        state_prefix_cached: vec![false],
        num_extends: 1,
        tables: tables(),
        ..BatchRows::default()
    }
}

/// A Prefill plan's remote decode: `rid`'s prompt done, `token` its first
/// output.
pub(crate) fn remote_decode(rid: &str, token: i32, candidates: Vec<i32>) -> BatchRows {
    BatchRows {
        request_ids: vec![rid.to_owned()],
        request_pool_indices: vec![0],
        input_lengths: vec![1],
        prefill_lengths: vec![PROMPT],
        decode_input_ids: vec![token],
        spec_candidate_ids: vec![candidates],
        tables: tables(),
        ..BatchRows::default()
    }
}

/// A Prefill plan's forward: `rid`'s whole prompt in one chunk.
pub(crate) fn prompt_forward(rid: &str) -> BatchRows {
    BatchRows {
        request_ids: vec![rid.to_owned()],
        request_pool_indices: vec![0],
        input_lengths: vec![PROMPT],
        prefill_lengths: vec![PROMPT],
        extend_prefix_lens: vec![0],
        state_prefix_cached: vec![false],
        num_extends: 1,
        tables: tables(),
        ..BatchRows::default()
    }
}

/// Push `frames` to a peer's control socket, as a foreign peer would.
pub(crate) fn push(port: u16, frames: Vec<Bytes>) {
    use zeromq::{Socket, SocketSend};
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut socket = zeromq::PushSocket::new();
        socket
            .connect(&format!("tcp://127.0.0.1:{port}"))
            .await
            .unwrap();
        socket
            .send(zeromq::ZmqMessage::try_from(frames).unwrap())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
    });
}

pub(crate) fn single_rank() -> (Mesh, Group) {
    let listener = Listener::bind("127.0.0.1").unwrap();
    let address = format!("127.0.0.1:{}", listener.port().unwrap());
    let mesh = Mesh::connect(0, listener, &[address], Duration::from_secs(5)).unwrap();
    (mesh, Group::new(0, vec![0], 0).unwrap())
}

pub(crate) fn peer_config(library: PathBuf, region: &[u8]) -> PeerConfig {
    PeerConfig {
        library,
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions: vec![(region.as_ptr() as usize, region.len())],
        engine_rank: 0,
        metrics: None,
    }
}

pub(crate) struct Pair {
    pub(crate) prefill: PrefillPeer,
    pub(crate) prefill_outbox: ts_pd::PrefillOutbox,
    pub(crate) decode: DecodePeer,
    pub(crate) decode_outbox: ts_pd::DecodeOutbox,
    pub(crate) bootstrap: BootstrapInfo,
    pub(crate) _server: BootstrapServer,
}

pub(crate) fn pair(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
) -> Pair {
    pair_with(library, source, destination, bootstrap_timeout, None)
}

pub(crate) fn pair_with(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    step_address: Option<usize>,
) -> Pair {
    pair_on_port(
        library,
        source,
        destination,
        bootstrap_timeout,
        step_address,
        0,
        "early",
    )
}

pub(crate) fn pair_on_port(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    step_address: Option<usize>,
    port: u16,
    decode_allocation_policy: &str,
) -> Pair {
    pair_on_port_with_metrics(
        library,
        source,
        destination,
        bootstrap_timeout,
        step_address,
        port,
        decode_allocation_policy,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_on_port_with_metrics(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    step_address: Option<usize>,
    port: u16,
    decode_allocation_policy: &str,
    metrics: Option<std::sync::Arc<ts_metrics::KvTransferMetrics>>,
) -> Pair {
    pair_configured(
        library,
        source,
        destination,
        bootstrap_timeout,
        step_address,
        port,
        decode_allocation_policy,
        metrics,
        Duration::from_secs(60),
        None,
        false,
    )
}

/// A pair whose Decode rank gives each receive phase `waiting_timeout`.
#[allow(dead_code)] // Used by the cancellation tests only.
pub(crate) fn pair_with_waiting_timeout(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    waiting_timeout: Duration,
) -> Pair {
    pair_configured(
        library,
        source,
        destination,
        bootstrap_timeout,
        None,
        0,
        "early",
        None,
        waiting_timeout,
        None,
        false,
    )
}

fn bootstrap_server(port: u16) -> std::io::Result<BootstrapServer> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match BootstrapServer::start(port, Registry::CacheLayouts) {
            // A parallel test's ephemeral listener may briefly claim a fixed restart port.
            Err(error)
                if port != 0
                    && error.kind() == std::io::ErrorKind::AddrInUse
                    && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            result => return result,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_configured(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    step_address: Option<usize>,
    port: u16,
    decode_allocation_policy: &str,
    metrics: Option<std::sync::Arc<ts_metrics::KvTransferMetrics>>,
    waiting_timeout: Duration,
    ready_control_key: Option<ts_pd::ready::ControlKey>,
    epd_admission: bool,
) -> Pair {
    pair_configured_with_layout(
        library,
        source,
        destination,
        bootstrap_timeout,
        step_address,
        port,
        decode_allocation_policy,
        metrics,
        waiting_timeout,
        ready_control_key,
        layout,
        epd_admission,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_configured_with_layout(
    library: PathBuf,
    source: &[u8],
    destination: &[u8],
    bootstrap_timeout: Duration,
    step_address: Option<usize>,
    port: u16,
    decode_allocation_policy: &str,
    metrics: Option<std::sync::Arc<ts_metrics::KvTransferMetrics>>,
    waiting_timeout: Duration,
    ready_control_key: Option<ts_pd::ready::ControlKey>,
    make_layout: fn(Option<u64>) -> String,
    epd_admission: bool,
) -> Pair {
    let server = bootstrap_server(port).unwrap();
    let port = server.port();
    let source_base = source.as_ptr() as u64;
    let parse = |wire: String| Contract::from_wire(wire.as_bytes()).unwrap();
    let (prefill, prefill_outbox) = PrefillPeer::start(PrefillConfig {
        peer: PeerConfig {
            metrics: metrics.clone(),
            ..peer_config(library.clone(), source)
        },
        layout: PrefillLayout {
            local: parse(make_layout(Some(source_base))),
            wire: parse(make_layout(None)),
            arena_base: source_base,
            tp_size: 1,
            tp_rank: 0,
            pp_rank: 0,
            fields_by_stage: vec![FIELDS.map(str::to_owned).to_vec()],
        },
        status_rank: 0,
        bootstrap_url: format!("http://127.0.0.1:{port}/route"),
        bootstrap_payload: json!({
            "role": "Prefill",
            "world_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "rank_ip": "127.0.0.1",
            "engine_rank": 0,
            "cache_layout": make_layout(None),
            "cache_fields_by_stage": [FIELDS],
            "decode_allocation_policy": decode_allocation_policy,
            "epd_admission": epd_admission,
        }),
        bootstrap_timeout,
        failed_session_ttl: Duration::from_secs(30),
        transfer_workers: 2,
        layerwise: step_address.map(|step_address| Layerwise {
            step_address,
            fields_by_step: FIELDS.map(|field| vec![field.to_owned()]).to_vec(),
            interval: 1,
        }),
    })
    .unwrap();
    let destination_base = destination.as_ptr() as u64;
    let (decode, decode_outbox) = DecodePeer::start(DecodeConfig {
        ready_control_port: ready_control_key.as_ref().map(|_| 0),
        ready_write_tasks: if ready_control_key.is_some() { 16 } else { 0 },
        ready_control_key,
        peer: PeerConfig {
            metrics,
            ..peer_config(library, destination)
        },
        arena_base: destination_base,
        layout: make_layout(Some(destination_base)).into_bytes(),
        tp_size: 1,
        tp_rank: 0,
        waiting_timeout,
        retirement_timeout: None,
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_max_failures: 2,
    })
    .unwrap();
    Pair {
        prefill,
        prefill_outbox,
        decode,
        decode_outbox,
        bootstrap: BootstrapInfo {
            host: "127.0.0.1".to_owned(),
            port,
            room: 4242,
        },
        _server: server,
    }
}

impl Pair {
    /// The forward thread hands over a Decode plan admitting `rid`.
    pub(crate) fn admit(&self, rid: &str) {
        self.decode_outbox
            .stage_remote_prefill(admission(rid))
            .unwrap();
        self.decode_outbox.hand_over_remote_prefill().unwrap();
    }

    /// The control thread publishes a Prefill plan's remote decode of `rid`.
    pub(crate) fn send(
        &mut self,
        rid: &str,
        token: i32,
        candidates: Vec<i32>,
    ) -> Result<(), String> {
        self.prefill
            .send_remote_decode(remote_decode(rid, token, candidates))
            .map_err(|error| error.to_string())
    }
}

/// The transferred pages of `destination` hold `source`'s bytes; the null
/// pages are untouched.
pub(crate) fn landed(destination: &[u8], source: &[u8]) -> bool {
    PAGES
        .iter()
        .all(|pages| destination[pages.clone()] == source[pages.clone()])
        && destination[..512].iter().all(|&byte| byte == 0)
        && destination[2048..2560].iter().all(|&byte| byte == 0)
}

/// Poll until `peer` reports an event.
pub(crate) fn next_event(peer: &mut dyn TransferPeer, mesh: &mut Mesh, group: &Group) -> PdEvent {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let mut events = peer.poll(mesh, group).unwrap();
        if let Some(event) = events.pop() {
            assert!(events.is_empty());
            return event;
        }
        assert!(Instant::now() < deadline, "no transfer event");
        thread::sleep(Duration::from_millis(5));
    }
}

/// Wait for failure and retirement, whether they arrive in one poll or separately.
pub(crate) fn expect_cancelled(
    peer: &mut dyn TransferPeer,
    rid: &str,
    mesh: &mut Mesh,
    group: &Group,
) {
    let expected = [
        PdEvent::Failed(rid.to_owned()),
        PdEvent::Stopped(rid.to_owned()),
    ];
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut seen = Vec::new();
    while seen.len() < expected.len() {
        seen.extend(peer.poll(mesh, group).unwrap());
        assert!(
            expected.starts_with(&seen),
            "unexpected cancellation events: {seen:?}"
        );
        if seen == expected {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "cancellation did not retire: {seen:?}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(seen, expected);
    assert!(!peer.has_in_flight());
}

/// An arena's bytes: a pattern, page by page.
pub(crate) fn pattern() -> Vec<u8> {
    (0..BYTES).map(|i| (i % 251) as u8 + 1).collect()
}

/// Run one request through `pair`, from registration to landing; a sleep
/// is refused on both sides while it is in flight.
pub(crate) fn transfer_one(pair: &mut Pair, rid: &str, room: u64, mesh: &mut Mesh, group: &Group) {
    let bootstrap = BootstrapInfo {
        room,
        ..pair.bootstrap.clone()
    };
    pair.prefill.register(rid, &bootstrap).unwrap();
    pair.decode.register(rid, &bootstrap).unwrap();
    let refused = pair.prefill_outbox.release_registration().unwrap_err();
    assert!(refused.contains("KV sends are in flight"), "{refused}");
    let refused = pair.decode_outbox.release_registration().unwrap_err();
    assert!(refused.contains("KV receives are in flight"), "{refused}");
    assert_eq!(
        next_event(&mut pair.decode, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, mesh, group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.send(rid, 777, Vec::new()).unwrap();
    assert_eq!(
        next_event(&mut pair.prefill, mesh, group),
        PdEvent::Succeeded(rid.to_owned())
    );
    assert!(matches!(
        next_event(&mut pair.decode, mesh, group),
        PdEvent::RemotePrefillDone(_)
    ));
}
