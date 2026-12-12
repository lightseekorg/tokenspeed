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

//! Exercise real transport lifecycle code against a CPU native library that
//! reuses endpoints and rejects stale remote handles or unregistered memory.

use super::*;
use crate::tests_support::NativeLibrary;

fn transport(library: &NativeLibrary, region: &[u8]) -> Arc<Transport> {
    let (incoming, _messages) = std::sync::mpsc::channel();
    Transport::start(
        &PeerConfig {
            library: library.path().to_owned(),
            local_ip: "127.0.0.1".to_owned(),
            protocol: "rdma".to_owned(),
            ib_device: String::new(),
            regions: vec![(region.as_ptr() as usize, region.len())],
            engine_rank: 0,
            memory_owner: None,
            metrics: None,
        },
        incoming,
    )
    .unwrap()
}

fn spans(source: &[u8], destination: &[u8]) -> [Copy; 1] {
    [Copy::Spans {
        sources: vec![source.as_ptr() as u64],
        destinations: vec![destination.as_ptr() as u64],
        lengths: vec![source.len() as u64],
    }]
}

/// The fixture assigns the lowest free endpoint. Keeping the current engine
/// alive during creation makes two wakes reuse the original endpoint.
fn reuse_endpoint(receiver: &Transport) {
    let session = receiver.session_id();
    for _ in 0..2 {
        receiver.release_regions().unwrap();
        receiver.restore_regions(true).unwrap();
    }
    assert_eq!(receiver.session_id(), session);
}

#[test]
fn cancellation_finishes_the_admitted_page_grid_and_skips_the_next_grid() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let library = NativeLibrary::new();
    let first_grid_len = DESCRIPTOR_BATCH + 1;
    let source = vec![7u8; first_grid_len + 1];
    let mut destination = vec![0u8; source.len()];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let destination_address = destination.as_mut_ptr() as i64;
    let grid = |pages: Vec<i64>| {
        Copy::Pages(PageGrid {
            dst_pages: pages.clone(),
            src_pages: pages,
            fields: vec![[source.as_ptr() as i64, 1, destination_address, 1, 1]],
        })
    };
    let copies = [
        grid((0..first_grid_len as i64).collect()),
        grid(vec![first_grid_len as i64]),
    ];
    let cancelled = AtomicBool::new(false);
    library.block_writes();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            sender.write_cache(&session, "cache", &copies, || {
                !cancelled.load(Ordering::Acquire)
            })
        });
        let entered = library.wait_write_entered(Duration::from_secs(5));
        cancelled.store(true, Ordering::Release);
        library.release_writes();
        assert!(entered, "first page grid did not reach the native write");
        assert!(matches!(
            writer.join().unwrap(),
            Err(ts_mooncake::Error::WriteCancelled)
        ));
    });
    assert_eq!(destination[..first_grid_len], source[..first_grid_len]);
    assert_eq!(destination[first_grid_len], 0);
}

#[test]
fn reused_endpoint_gets_fresh_native_keys_for_page_writes() {
    let library = NativeLibrary::new();
    let mut source = vec![7u8; 32];
    let mut destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let copies = [Copy::Pages(PageGrid {
        src_pages: vec![0],
        dst_pages: vec![0],
        fields: vec![[
            source.as_ptr() as i64,
            32,
            destination.as_ptr() as i64,
            32,
            32,
        ]],
    })];
    sender
        .write_cache(&session, "cache-before", &copies, || true)
        .unwrap();
    assert_eq!(destination, source);

    // A Prefill sleep must retain the history of its remote cache handles.
    sender.release_regions().unwrap();
    sender.restore_regions(false).unwrap();
    reuse_endpoint(&receiver);
    destination.fill(0);
    source.fill(9);
    assert!(matches!(
        sender.write(&session, &copies),
        Err(ts_mooncake::Error::Transfer { status: -2, .. })
    ));
    assert_eq!(destination, vec![0u8; 32]);

    sender
        .write_cache(&session, "cache-after", &copies, || true)
        .unwrap();
    assert_eq!(destination, source);
    source.fill(11);
    sender
        .write_cache(&session, "cache-after", &copies, || true)
        .unwrap();
    assert_eq!(destination, source);
}

#[test]
fn release_and_resume_cover_both_public_and_private_source_registrations() {
    let library = NativeLibrary::new();
    let source = vec![3u8; 32];
    let mut destination = vec![0u8; 32];
    let mut public_destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let copies = spans(&source, &destination);
    sender
        .write_cache(&session, "cache-before", &copies, || true)
        .unwrap();
    reuse_endpoint(&receiver);
    sender
        .write_cache(&session, "cache-after", &copies, || true)
        .unwrap();
    assert_eq!(destination, source);

    // An independent peer lets the public engine use a valid remote handle,
    // so a subsequent failure can only be its missing source registration.
    let public_receiver = transport(&library, &public_destination);
    let public_session = public_receiver.session_id();
    let public_copies = spans(&source, &public_destination);
    sender.write(&public_session, &public_copies).unwrap();
    assert_eq!(public_destination, source);

    sender.release_regions().unwrap();
    destination.fill(0);
    public_destination.fill(0);
    // Probe both registrations directly while the memory is released.
    let private = sender.cache_sender.lock().unwrap().engine.clone();
    assert!(matches!(
        Transport::write_on_engine(&private, &session, &copies, || true),
        Err(ts_mooncake::Error::Transfer { status: -3, .. })
    ));
    assert!(matches!(
        sender.write(&public_session, &public_copies),
        Err(ts_mooncake::Error::Transfer { status: -3, .. })
    ));
    assert_eq!(destination, vec![0u8; 32]);
    assert_eq!(public_destination, vec![0u8; 32]);

    sender.restore_regions(false).unwrap();
    sender
        .write_cache(&session, "cache-after", &copies, || true)
        .unwrap();
    sender.write(&public_session, &public_copies).unwrap();
    assert_eq!(destination, source);
    assert_eq!(public_destination, source);
}

#[test]
fn replacing_cache_sender_preserves_the_advertised_epd_receiver() {
    let library = NativeLibrary::new();
    let source = vec![5u8; 32];
    let destination = vec![0u8; 32];
    let mut embedding = vec![13u8; 32];
    let embedding_pool = vec![0u8; 32];
    let prefill = transport(&library, &source);
    let decode = transport(&library, &destination);
    let encoder = transport(&library, &embedding);
    let advertised_session = prefill.session_id();
    // EPD pools are registered separately from the KV arena.
    prefill
        .engine()
        .register(embedding_pool.as_ptr() as usize, embedding_pool.len())
        .unwrap();
    let embedding_copies = spans(&embedding, &embedding_pool);
    encoder
        .write(&advertised_session, &embedding_copies)
        .unwrap();
    assert_eq!(embedding_pool, embedding);

    let decode_session = decode.session_id();
    let cache_copies = spans(&source, &destination);
    prefill
        .write_cache(&decode_session, "cache-before", &cache_copies, || true)
        .unwrap();
    reuse_endpoint(&decode);
    prefill
        .write_cache(&decode_session, "cache-after", &cache_copies, || true)
        .unwrap();
    assert_eq!(destination, source);
    assert_eq!(prefill.session_id(), advertised_session);

    prefill.release_regions().unwrap();
    embedding.fill(17);
    encoder
        .write(&advertised_session, &embedding_copies)
        .unwrap();
    assert_eq!(embedding_pool, embedding);
    prefill.restore_regions(false).unwrap();
    embedding.fill(19);
    encoder
        .write(&advertised_session, &embedding_copies)
        .unwrap();
    assert_eq!(embedding_pool, embedding);
}

#[test]
fn deregistration_failure_emits_ranked_errors_and_keeps_the_registration_live() {
    use std::{io::Read, os::unix::net::UnixStream};

    // Both protocols use the CPU native fixture; this tests error routing,
    // not the hardware's deregistration or DMA-fencing guarantees.
    for protocol in ["rdma", "ascend_direct"] {
        let stage = "memory_release";
        {
            let library = NativeLibrary::new();
            let source = vec![7; 32];
            let destination = vec![0; 32];
            let sender = transport(&library, &source);
            let (incoming, _messages) = std::sync::mpsc::channel();
            let receiver = Transport::start(
                &PeerConfig {
                    library: library.path().to_owned(),
                    local_ip: "127.0.0.1".to_owned(),
                    protocol: protocol.to_owned(),
                    ib_device: String::new(),
                    regions: vec![(destination.as_ptr() as usize, destination.len())],
                    engine_rank: 3,
                    memory_owner: None,
                    metrics: Some(library.retirement_metrics()),
                },
                incoming,
            )
            .unwrap();
            receiver.release_regions().unwrap();
            assert!(library.retirement_samples().is_empty());
            receiver.restore_regions(false).unwrap();
            let session = receiver.session_id();
            let (writer, mut reader) = UnixStream::pair().unwrap();
            let subscriber = tracing_subscriber::fmt()
                .without_time()
                .with_ansi(false)
                .with_writer(move || writer.try_clone().unwrap())
                .finish();
            library.fail_unregistrations();
            tracing::subscriber::with_default(subscriber, || {
                let result = receiver.release_regions();
                assert!(result.unwrap_err().contains("memory must remain allocated"));
            });
            sender
                .write(&session, &spans(&source, &destination))
                .unwrap();
            assert_eq!(source, destination);
            let samples = library.retirement_samples();
            assert_eq!(
                samples,
                vec![serde_json::json!({
                    "value": 1.0, "labels": {"model_name": "model", "app_key": "app", "protocol": protocol, "stage": stage, "rank": "3"}
                })]
            );
            let mut log = String::new();
            reader.read_to_string(&mut log).unwrap();
            assert!(
                log.contains("ERROR") && log.contains("event=ts_transfer_deregistration_failed"),
                "{log}"
            );
            assert!(
                log.contains("rank=3") && log.contains(protocol) && log.contains(stage),
                "{log}"
            );
            assert!(
                log.contains("failed_regions=1") && log.contains("memory must remain allocated"),
                "{log}"
            );
        }
    }
}

#[test]
fn registered_memory_owner_survives_native_teardown_and_failed_unregister() {
    for (restore, fail) in [(false, false), (false, true), (true, true)] {
        let library = NativeLibrary::new();
        let memory = Arc::new(vec![7u8; 64]);
        let owner = Arc::downgrade(&memory);
        let (incoming, _) = mpsc::channel();
        let transport = Transport::start(
            &PeerConfig {
                library: library.path().to_owned(),
                local_ip: "127.0.0.1".into(),
                protocol: "tcp".into(),
                ib_device: String::new(),
                regions: vec![(memory.as_ptr() as usize, memory.len())],
                memory_owner: Some(memory.clone()),
                engine_rank: 0,
                metrics: None,
            },
            incoming,
        )
        .unwrap();
        drop(memory);
        if restore {
            transport.release_regions().unwrap();
            transport.restore_regions(true).unwrap();
            // Rotating a sender session must register the same backing owner.
            transport
                .write_cache("127.0.0.1:1", "old", &[], || true)
                .unwrap();
            transport
                .write_cache("127.0.0.1:1", "new", &[], || true)
                .unwrap();
        }
        if fail {
            library.fail_unregistrations();
            drop(transport);
            assert!(
                owner.upgrade().is_some(),
                "quarantine lost the allocation owner"
            );
        } else {
            library.block_destroy();
            let completion = transport.shutdown_completion();
            let close = std::thread::spawn(move || drop(transport));
            let entered = library.wait_destroy_entered(Duration::from_secs(3));
            let alive = owner.upgrade().is_some();
            let waiting = completion.recv_timeout(Duration::from_millis(50));
            library.release_destroy();
            close.join().unwrap();
            assert!(entered && alive);
            assert_eq!(waiting, Err(mpsc::RecvTimeoutError::Timeout));
            assert!(owner.upgrade().is_none());
        }
    }
}
