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
use std::time::Instant;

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

/// One cache-addressed write, as the Prefill peer issues it: the engine that
/// addresses `cache_id` on `session`, then its copies.
fn write_cache(
    sender: &Transport,
    session: &str,
    cache_id: &str,
    copies: &[Copy],
) -> Result<(), WriteFailure> {
    let engine = sender.cache_engine(session, cache_id, &mut || {})?;
    Transport::write_on_engine(&engine, session, copies, &|| {})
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
    write_cache(&sender, &session, "cache-before", &copies).unwrap();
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

    write_cache(&sender, &session, "cache-after", &copies).unwrap();
    assert_eq!(destination, source);
    source.fill(11);
    write_cache(&sender, &session, "cache-after", &copies).unwrap();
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
    write_cache(&sender, &session, "cache-before", &copies).unwrap();
    reuse_endpoint(&receiver);
    write_cache(&sender, &session, "cache-after", &copies).unwrap();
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
    // A native call that returned an error may still have been submitted.
    assert!(matches!(
        write_cache(&sender, &session, "cache-after", &copies),
        Err(WriteFailure::Uncertain(ts_mooncake::Error::Transfer {
            status: -3,
            ..
        }))
    ));
    assert!(matches!(
        sender.write(&public_session, &public_copies),
        Err(ts_mooncake::Error::Transfer { status: -3, .. })
    ));
    assert_eq!(destination, vec![0u8; 32]);
    assert_eq!(public_destination, vec![0u8; 32]);

    sender.restore_regions(false).unwrap();
    write_cache(&sender, &session, "cache-after", &copies).unwrap();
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
    write_cache(&prefill, &decode_session, "cache-before", &cache_copies).unwrap();
    reuse_endpoint(&decode);
    write_cache(&prefill, &decode_session, "cache-after", &cache_copies).unwrap();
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
        for stage in ["memory_release", "revocation"] {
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
                let result = if stage == "memory_release" {
                    receiver.release_regions()
                } else {
                    let replaced = receiver.install_engine(receiver.fresh_engine().unwrap());
                    let result = receiver.deregister(&replaced);
                    // Hold the old engine through the write proving its keys
                    // still work after failed deregistration.
                    sender
                        .write(&session, &spans(&source, &destination))
                        .unwrap();
                    result
                };
                assert!(result.unwrap_err().contains("memory must remain allocated"));
            });
            if stage == "memory_release" {
                sender
                    .write(&session, &spans(&source, &destination))
                    .unwrap();
            }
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
fn a_write_whose_engine_cannot_start_never_reached_the_transport() {
    let library = NativeLibrary::new();
    let source = vec![21u8; 32];
    let mut destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let copies = spans(&source, &destination);
    write_cache(&sender, &session, "cache-before", &copies).unwrap();
    assert_eq!(destination, source);
    // The next cache incarnation needs a fresh engine, which cannot start:
    // the call failed before it submitted any copy.
    destination.fill(0);
    library.fail_creates();
    let failure = write_cache(&sender, &session, "cache-after", &copies).unwrap_err();
    assert!(
        matches!(&failure, WriteFailure::NotSubmitted(_)),
        "{failure:?}"
    );
    assert!(!failure.may_have_landed());
    assert_eq!(destination, vec![0u8; 32]);
}

#[test]
fn a_write_whose_regions_cannot_register_never_reached_the_transport() {
    let library = NativeLibrary::new();
    let source = vec![25u8; 32];
    let mut destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let copies = spans(&source, &destination);
    write_cache(&sender, &session, "cache-before", &copies).unwrap();
    assert_eq!(destination, source);
    destination.fill(0);
    // The fresh sender engine starts but cannot register the regions.
    library.fail_registers();
    let failure = write_cache(&sender, &session, "cache-after", &copies).unwrap_err();
    assert!(
        matches!(&failure, WriteFailure::NotSubmitted(_)),
        "{failure:?}"
    );
    assert_eq!(destination, vec![0u8; 32]);
}

#[test]
fn a_batch_that_failed_partway_may_have_landed() {
    let library = NativeLibrary::new();
    let source = vec![27u8; 32];
    let destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    let copies = [
        Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: vec![destination.as_ptr() as u64],
            lengths: vec![32],
        },
        // An unregistered destination fails the second native call.
        Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: vec![0xdead_0000u64],
            lengths: vec![32],
        },
    ];
    let failure = write_cache(&sender, &session, "cache", &copies).unwrap_err();
    assert!(
        matches!(&failure, WriteFailure::Uncertain(_)),
        "{failure:?}"
    );
    // The first copy landed before the failure.
    assert_eq!(destination, source);
}

#[test]
fn an_argument_error_before_any_call_is_not_submitted() {
    let library = NativeLibrary::new();
    let source = vec![5u8; 32];
    let destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    // The wrapper rejects mismatched columns before the native call.
    let copies = [Copy::Spans {
        sources: vec![source.as_ptr() as u64],
        destinations: Vec::new(),
        lengths: vec![32],
    }];
    let failure = write_cache(&sender, &session, "cache", &copies).unwrap_err();
    assert!(
        matches!(&failure, WriteFailure::NotSubmitted(_)),
        "{failure:?}"
    );
}

#[test]
fn an_argument_error_after_an_issued_call_may_have_landed() {
    let library = NativeLibrary::new();
    let source = vec![6u8; 32];
    let destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    // The first copy is issued; the second's columns disagree, so its
    // precheck classifies the batch as possibly landed.
    let copies = [
        Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: vec![destination.as_ptr() as u64],
            lengths: vec![32],
        },
        Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: Vec::new(),
            lengths: vec![32],
        },
    ];
    let failure = write_cache(&sender, &session, "cache", &copies).unwrap_err();
    assert!(
        matches!(&failure, WriteFailure::Uncertain(_)),
        "{failure:?}"
    );
    assert_eq!(destination, source);
}

#[test]
fn a_batch_of_short_native_calls_is_not_a_stalled_write() {
    let library = NativeLibrary::new();
    let source = vec![11u8; 32];
    let destination = vec![0u8; 32];
    let sender = transport(&library, &source);
    let receiver = transport(&library, &destination);
    let session = receiver.session_id();
    // Six native calls of ~250 ms each: the batch outlives a 1 s budget,
    // but no single call does.
    library.delay_writes(250_000);
    let copies: Vec<Copy> = (0..6)
        .map(|_| Copy::Spans {
            sources: vec![source.as_ptr() as u64],
            destinations: vec![destination.as_ptr() as u64],
            lengths: vec![32],
        })
        .collect();
    let watch = crate::watchdog::WriteWatch::default();
    let budget = Duration::from_secs(1);
    let in_flight = |room: u64| crate::watchdog::InFlightWrite {
        room,
        endpoint: "10.0.0.1".to_owned(),
        port: 4000,
        session: session.clone(),
        started: Instant::now(),
    };
    // Reading the whole batch as one age reports a stall the device never
    // had.
    let engine = sender.cache_engine(&session, "cache", &mut || {}).unwrap();
    let writing = watch.begin(in_flight(1));
    Transport::write_on_engine(&engine, &session, &copies, &|| {}).unwrap();
    assert_eq!(watch.snapshot(Instant::now(), budget).count, 1);
    drop(writing);
    // Ticking at each native call boundary: the last call returned inside the
    // budget, so nothing is stalled.
    let writing = watch.begin(in_flight(2));
    let calls = std::cell::Cell::new(0usize);
    Transport::write_on_engine(&engine, &session, &copies, &|| {
        calls.set(calls.get() + 1);
        writing.touch();
        // Read the clock right after the report: scheduler delay before the
        // next call must not turn a healthy batch into a failure.
        let at = Instant::now();
        // The batch is still running: no single call has outlived the
        // budget, so nothing may be stalled between calls.
        assert_eq!(
            watch.snapshot(at, budget).count,
            0,
            "a healthy batch looked stalled at call {}",
            calls.get()
        );
    })
    .unwrap();
    assert_eq!(calls.get(), 6, "one progress report per native call");
    // The last report restarted the budget; a delay between the final call
    // returning and this line must not count as a stall.
    let at = Instant::now();
    assert_eq!(watch.snapshot(at, budget).count, 0);
    drop(writing);
}
