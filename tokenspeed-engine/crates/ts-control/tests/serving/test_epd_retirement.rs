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

#[path = "../../../ts-pd/src/tests_support.rs"]
mod native;

#[tokio::test(flavor = "multi_thread")]
async fn epd_memory_release_waits_for_remote_write_retirement_after_request_failure() {
    let library = native::NativeLibrary::new();
    let source = vec![0x41u8; 3];
    let destination = vec![0x5au8; 3];
    let peer = |regions| PeerConfig {
        library: library.path().to_path_buf(),
        local_ip: "127.0.0.1".to_owned(),
        protocol: "rdma".to_owned(),
        ib_device: String::new(),
        regions,
        engine_rank: 0,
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
                    slot_bytes: 3,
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
        rows: 3,
        hidden: 1,
        dtype: "torch.uint8".to_owned(),
        nbytes: 3,
        deepstack_source: 0,
        deepstack_width: 0,
        deepstack_nbytes: 0,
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
