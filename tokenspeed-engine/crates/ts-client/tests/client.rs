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

//! The client against fake engines over real ZMQ sockets.

mod common;

use std::time::Duration;

use common::{ipc_address, start, FakeEngine, Role};
use ts_client::{
    ClientConfig, ClientListener, EngineClient, Error, LoadBalance, OutputChunk, RequestStream,
    Routing, StreamError,
};
use ts_wire::{
    control::{FlushCacheReqInput, IsSchedulerPausedReqInput},
    ControlOutput, ControlRequest, EncodeRequest, EngineRequest, SamplingParams,
    TokenizedGenerateReqInput,
};

fn config(handshake_address: &str, num_engines: u16, routing: Routing) -> ClientConfig {
    ClientConfig {
        handshake_address: handshake_address.to_owned(),
        input_address: ipc_address("input"),
        output_address: ipc_address("output"),
        first_engine_index: 0,
        num_engines,
        routing,
        handshake_timeout: Duration::from_secs(10),
        send_timeout: Duration::from_secs(5),
    }
}

async fn connect(num_engines: u16, routing: Routing) -> (EngineClient, Vec<FakeEngine>) {
    let handshake_address = ipc_address("handshake");
    let client = tokio::spawn(EngineClient::connect(config(
        &handshake_address,
        num_engines,
        routing,
    )));
    let engines = (0..num_engines)
        .map(|index| {
            start(
                &handshake_address,
                index,
                i64::from(index),
                i64::from(num_engines),
            )
        })
        .collect();
    (client.await.unwrap().unwrap(), engines)
}

async fn connect_silent(num_engines: u16) -> (EngineClient, Vec<FakeEngine>) {
    let handshake = ipc_address("silent-handshake");
    let listener = ClientListener::bind(config(
        &handshake,
        num_engines,
        Routing::Aggregated(LoadBalance::RoundRobin),
    ))
    .await
    .unwrap();
    let engines = (0..num_engines)
        .map(|index| {
            common::start_as(
                &handshake,
                index,
                i64::from(index),
                i64::from(num_engines),
                Role::SilentScheduler,
            )
        })
        .collect();
    (listener.accept().await.unwrap(), engines)
}

/// A request; `max_new_tokens = None` keeps it running until aborted.
fn request(rid: &str, max_new_tokens: Option<i64>) -> TokenizedGenerateReqInput {
    let sampling_params = SamplingParams {
        max_new_tokens,
        ..Default::default()
    };
    TokenizedGenerateReqInput {
        input_ids: Some(vec![1, 2, 3]),
        stream: true,
        ..TokenizedGenerateReqInput::new(rid, sampling_params)
    }
}

async fn next(stream: &mut RequestStream) -> Option<Result<OutputChunk, StreamError>> {
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("output in time")
}

async fn collect(mut stream: RequestStream) -> Vec<OutputChunk> {
    let mut chunks = Vec::new();
    while let Some(chunk) = next(&mut stream).await {
        chunks.push(chunk.unwrap());
    }
    chunks
}

fn tokens(chunks: &[OutputChunk]) -> Vec<i32> {
    chunks.iter().flat_map(|c| c.output_ids.clone()).collect()
}

#[tokio::test]
async fn malformed_output_closes_controls_streams_and_late_subscribers() {
    // A truncated, otherwise valid control reply and an invalid msgpack tag.
    let mut truncated = ts_wire::EngineOutput::Control(Box::new(ControlOutput::FlushCache(
        ts_wire::control::FlushCacheReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
        },
    )))
    .to_frames();
    let last = truncated.last_mut().unwrap();
    *last = last.slice(..last.len() - 1);
    let ts_wire::EngineOutput::Batch(mut mismatched) = ts_wire::EngineOutput::from_frames(
        &common::load_batch(0, &std::collections::HashSet::new()),
    )
    .unwrap() else {
        unreachable!()
    };
    mismatched.rids = Some(vec!["pending-stream".to_owned()]);
    for frames in [
        truncated,
        vec![bytes::Bytes::from_static(b"\xc1")],
        ts_wire::EngineOutput::Batch(mismatched).to_frames(),
    ] {
        let hs = ipc_address("malformed-output");
        let listener =
            ClientListener::bind(config(&hs, 1, Routing::Aggregated(LoadBalance::RoundRobin)))
                .await
                .unwrap();
        let mut engine = common::start_as(&hs, 0, 0, 1, Role::UnansweredScheduler);
        let client = std::sync::Arc::new(listener.accept().await.unwrap());
        let mut stream = client
            .generate(request("pending-stream", None))
            .await
            .unwrap();
        assert!(next(&mut stream).await.unwrap().is_ok());
        let control = {
            let client = client.clone();
            tokio::spawn(async move {
                client
                    .control(ControlRequest::FlushCache(FlushCacheReqInput {
                        rid: None,
                        http_worker_ipc: None,
                    }))
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            while !matches!(
                engine.received.recv().await,
                Some(EngineRequest::Control(_))
            ) {}
        })
        .await
        .unwrap();
        let queued = {
            let client = client.clone();
            tokio::spawn(async move {
                client
                    .control(ControlRequest::FlushCache(FlushCacheReqInput {
                        rid: None,
                        http_worker_ipc: None,
                    }))
                    .await
            })
        };
        engine.raw_output(frames).await;
        let reason = tokio::time::timeout(Duration::from_secs(5), client.wait_closed())
            .await
            .unwrap();
        assert!(matches!(reason, StreamError::Protocol(_)));
        for operation in [control, queued] {
            assert!(matches!(
                tokio::time::timeout(Duration::from_secs(5), operation)
                    .await
                    .unwrap()
                    .unwrap(),
                Err(Error::Unavailable(StreamError::Protocol(_)))
            ));
        }
        assert_eq!(next(&mut stream).await, Some(Err(reason.clone())));
        assert_eq!(client.in_flight(), [0]);
        assert_eq!(client.wait_closed().await, reason);
        assert!(matches!(
            client.generate(request("after-failure", Some(1))).await,
            Err(Error::Unavailable(StreamError::Protocol(_)))
        ));
    }
}

#[tokio::test]
async fn streams_tokens_until_finished() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    assert_eq!(client.engines()[0].ready.max_model_len, 4096);
    assert!(client.fresh_loads(Duration::from_secs(3)).is_empty());

    let chunks = collect(client.generate(request("r1", Some(3))).await.unwrap()).await;
    assert_eq!(tokens(&chunks), [1, 2, 3]);
    let last = chunks.last().unwrap();
    assert_eq!(last.finish_reason.as_deref(), Some("length"));
    assert_eq!((last.prompt_tokens, last.completion_tokens), (3, 3));
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.reasoning_tokens)
            .collect::<Vec<_>>(),
        [10, 20, 30]
    );
    assert!(chunks[..2].iter().all(|c| c.finish_reason.is_none()));
    assert!(chunks
        .iter()
        .all(|c| c.output_token_cumulative_probs.is_empty()));
    assert_eq!(client.in_flight(), [0]);
    assert_eq!(client.loads()[0].kv_total_pages, 100);
    let snapshots = client.fresh_loads(Duration::from_secs(3));
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].0, 0);
    assert_eq!(snapshots[0].1.kv_used_pages, 7);
    assert_eq!(snapshots[0].1.kv_active_pages, 0);
    assert_eq!(snapshots[0].1.num_resident_tokens, Some(0));
    assert_eq!(snapshots[0].1.num_waiting_uncached_tokens, Some(0));
    assert!(client.fresh_loads(Duration::ZERO).is_empty());
}

#[tokio::test]
async fn selected_token_probabilities_survive_the_wire_and_owned_output_chunks() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let chunks = collect(
        client
            .generate(TokenizedGenerateReqInput {
                return_logprob: true,
                ..request("scored", Some(3))
            })
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(tokens(&chunks), [1, 2, 3]);
    assert_eq!(
        chunks
            .iter()
            .flat_map(|c| c.output_token_logprobs.iter().copied())
            .collect::<Vec<_>>(),
        [-0.1, -0.2, -0.3],
    );
    assert_eq!(
        chunks
            .iter()
            .flat_map(|c| c.output_token_cumulative_probs.iter().copied())
            .collect::<Vec<_>>(),
        [0.1, 0.2, 0.3],
    );
    assert_eq!(
        chunks.last().unwrap().finish_reason.as_deref(),
        Some("length")
    );
}

#[tokio::test]
async fn pinned_requests_go_to_their_rank() {
    let (client, _engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    for _ in 0..2 {
        let pinned = TokenizedGenerateReqInput {
            data_parallel_rank: Some(1),
            ..request(&format!("pinned-{}", client.in_flight()[1]), Some(1))
        };
        let chunks = collect(client.generate(pinned).await.unwrap()).await;
        assert_eq!(tokens(&chunks), [1001]);
        assert!(client.fresh_loads(Duration::from_secs(3)).is_empty());
    }
    let out_of_range = TokenizedGenerateReqInput {
        data_parallel_rank: Some(2),
        ..request("bad-pin", Some(1))
    };
    assert!(matches!(
        client.generate(out_of_range).await,
        Err(Error::InvalidRequest(_))
    ));
}

#[tokio::test]
async fn round_robin_cycles_through_engines() {
    let (client, _engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut first_tokens = Vec::new();
    for i in 0..4 {
        let chunks = collect(
            client
                .generate(request(&format!("r{i}"), Some(1)))
                .await
                .unwrap(),
        )
        .await;
        first_tokens.push(tokens(&chunks)[0]);
    }
    assert_eq!(first_tokens, [1, 1001, 1, 1001]);
}

#[tokio::test]
async fn least_in_flight_spreads_running_requests() {
    let (client, _engines) = connect(2, Routing::Aggregated(LoadBalance::LeastInFlight)).await;
    let mut a = client.generate(request("a", None)).await.unwrap();
    let mut b = client.generate(request("b", None)).await.unwrap();
    let mut served = vec![
        next(&mut a).await.unwrap().unwrap().output_ids[0],
        next(&mut b).await.unwrap().unwrap().output_ids[0],
    ];
    served.sort();
    assert_eq!(served, [1, 1001]);
    assert_eq!(client.in_flight(), [1, 1]);
}

#[tokio::test]
async fn bootstrap_room_selects_the_rank() {
    let (client, _engines) = connect(2, Routing::BootstrapRoom).await;
    let with_room = TokenizedGenerateReqInput {
        bootstrap_room: Some(7),
        ..request("room", Some(1))
    };
    let chunks = collect(client.generate(with_room).await.unwrap()).await;
    assert_eq!(tokens(&chunks), [1001]);
    assert!(matches!(
        client.generate(request("no-room", Some(1))).await,
        Err(Error::InvalidRequest(_))
    ));
}

#[tokio::test]
async fn a_pinned_decode_request_goes_to_its_rank_not_the_rooms() {
    let (client, _engines) = connect(2, Routing::BootstrapRoom).await;
    // Room 7 names rank 1; the pin wins.
    let pinned = TokenizedGenerateReqInput {
        bootstrap_room: Some(7),
        data_parallel_rank: Some(0),
        ..request("pinned", Some(1))
    };
    let chunks = collect(client.generate(pinned).await.unwrap()).await;
    assert_eq!(tokens(&chunks), [1]);
    let out_of_range = TokenizedGenerateReqInput {
        bootstrap_room: Some(7),
        data_parallel_rank: Some(2),
        ..request("bad-pin", Some(1))
    };
    assert!(matches!(
        client.generate(out_of_range).await,
        Err(Error::InvalidRequest(_))
    ));
    // A pin does not replace the room the engines bootstrap on.
    let no_room = TokenizedGenerateReqInput {
        data_parallel_rank: Some(0),
        ..request("pin-no-room", Some(1))
    };
    assert!(matches!(
        client.generate(no_room).await,
        Err(Error::InvalidRequest(_))
    ));
}

#[tokio::test]
async fn abort_preserves_a_queued_engine_finish() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let stream = client.generate(request("r1", Some(1))).await.unwrap();
    collect(client.generate(request("barrier", Some(1))).await.unwrap()).await;
    assert!(!client.abort("r1").await.unwrap());
    let chunks = collect(stream).await;
    assert_eq!(tokens(&chunks), [1]);
    assert_eq!(chunks[0].finish_reason.as_deref(), Some("length"));
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn cancel_closes_a_silent_abort_stream_and_preserves_survivors_and_controls() {
    let (client, mut engines) = connect_silent(2).await;
    let mut cancelled = client.generate(request("cancelled", None)).await.unwrap();
    let mut survivor = client.generate(request("survivor", None)).await.unwrap();
    assert_eq!(next(&mut cancelled).await.unwrap().unwrap().output_ids, [1]);
    assert_eq!(
        next(&mut survivor).await.unwrap().unwrap().output_ids,
        [1001]
    );
    assert!(client.cancel("cancelled").await.unwrap());
    assert_eq!(
        next(&mut cancelled).await,
        Some(Err(StreamError::Cancelled))
    );
    assert_eq!(next(&mut cancelled).await, None);
    assert_eq!(client.in_flight(), [0, 1]);
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["cancelled".into()])
    );
    assert!(!client.cancel("cancelled").await.unwrap());
    assert!(!client.cancel("unknown").await.unwrap());

    // Outputs already in transit may arrive after local closure.
    engines[0].output("cancelled", 2, None).await;
    engines[0].output("cancelled", 3, Some("length")).await;
    engines[1].output("survivor", 2, None).await;
    assert_eq!(
        next(&mut survivor).await.unwrap().unwrap().output_ids,
        [1002]
    );
    assert_eq!(client.in_flight(), [0, 1]);
    let replies = client
        .control(ControlRequest::IsSchedulerPaused(
            IsSchedulerPausedReqInput {
                rid: None,
                http_worker_ipc: None,
            },
        ))
        .await
        .unwrap();
    assert_eq!(replies.len(), 2);
    engines[1].output("survivor", 3, Some("length")).await;
    let last = next(&mut survivor).await.unwrap().unwrap();
    assert_eq!(last.output_ids, [1003]);
    assert_eq!(last.finish_reason.as_deref(), Some("length"));
    assert_eq!(next(&mut survivor).await, None);
    assert_eq!(client.in_flight(), [0, 0]);
}

#[test]
fn native_output_trace_records_only_verified_cpu_rows_with_their_request_identity() {
    use std::collections::BTreeMap;
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    };
    use tracing::{
        field::{Field, Visit},
        span::{Attributes, Id, Record},
        Event, Metadata, Subscriber,
    };

    struct Fields<'a>(&'a mut BTreeMap<String, String>);
    impl Visit for Fields<'_> {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
    }
    struct OutputEvents {
        rows: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
        next_span: AtomicU64,
    }
    impl Subscriber for OutputEvents {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == "ts_client::native_output"
        }
        fn new_span(&self, _attributes: &Attributes<'_>) -> Id {
            Id::from_u64(self.next_span.fetch_add(1, Ordering::Relaxed))
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = BTreeMap::new();
            event.record(&mut Fields(&mut fields));
            if fields
                .get("event")
                .is_some_and(|value| value == "native_output_verified")
            {
                self.rows.lock().unwrap().push(fields);
            }
        }
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
        fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
            Some(tracing::level_filters::LevelFilter::TRACE)
        }
    }
    let rows = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = tracing::subscriber::set_default(OutputEvents {
        rows: rows.clone(),
        next_span: AtomicU64::new(1),
    });
    let chunks = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
            engines[0].output("not-owned", 9, Some("length")).await;
            collect(
                client
                    .generate(request("trace-owned", Some(2)))
                    .await
                    .unwrap(),
            )
            .await
        });
    assert_eq!(tokens(&chunks), [1, 2]);
    let rows = rows.lock().unwrap();
    assert_eq!(rows.len(), chunks.len());
    for (row, chunk) in rows.iter().zip(&chunks) {
        assert_eq!(row["rid"], "trace-owned");
        assert_eq!(row["engine_index"], "0");
        assert_eq!(row["output_ids"], format!("{:?}", chunk.output_ids));
        assert_eq!(
            row["completion_tokens"],
            chunk.completion_tokens.to_string()
        );
    }
}

#[tokio::test]
async fn abort_for_drain_keeps_native_owner_and_delivers_later_terminal() {
    let (client, mut engines) = connect_silent(1).await;
    let mut stream = client.generate(request("draining", None)).await.unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    let first = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(first.output_ids, [1]);
    assert!(client.abort_for_drain("draining").await.unwrap());
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["draining".into()])
    );
    assert_eq!(client.in_flight(), [1]);
    assert!(
        matches!(client.generate(request("draining", Some(1))).await,
        Err(Error::DuplicateRequestId(rid)) if rid == "draining")
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(20), stream.next())
            .await
            .is_err()
    );
    engines[0].output("draining", 2, Some("length")).await;
    let terminal = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(terminal.output_ids, [2]);
    assert_eq!(terminal.finish_reason.as_deref(), Some("length"));
    assert_eq!(next(&mut stream).await, None);
    assert_eq!(client.in_flight(), [0]);
    assert!(!client.abort_for_drain("draining").await.unwrap());
    assert_eq!(
        tokens(&collect(client.generate(request("fresh", Some(1))).await.unwrap()).await),
        [1]
    );
}

#[tokio::test]
async fn abort_closes_a_silent_stream_after_queued_outputs() {
    let (client, mut engines) = connect_silent(1).await;
    let mut stream = client
        .generate(TokenizedGenerateReqInput {
            return_logprob: true,
            ..request("r", None)
        })
        .await
        .unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    engines[0].output("r", 2, None).await;
    collect(client.generate(request("barrier", Some(1))).await.unwrap()).await;
    assert_eq!(client.in_flight(), [1]);
    assert!(client.abort("r").await.unwrap());
    assert_eq!(client.in_flight(), [0]);
    assert!(!client.abort("r").await.unwrap());
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["r".into()])
    );
    let first = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(first.output_ids, [1]);
    assert_eq!(first.finish_reason, None);
    assert_eq!(first.output_token_logprobs, [-0.1]);
    let latest = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(latest.output_ids, [2]);
    assert_eq!(latest.finish_reason, None);
    let terminal = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(terminal.finish_reason.as_deref(), Some("abort"));
    assert_eq!(terminal.prompt_tokens, latest.prompt_tokens);
    assert_eq!(terminal.completion_tokens, latest.completion_tokens);
    assert_eq!(terminal.cached_tokens, latest.cached_tokens);
    assert_eq!(terminal.reasoning_tokens, latest.reasoning_tokens);
    assert_eq!(terminal.spec_verify_ct, latest.spec_verify_ct);
    assert!(terminal.output_ids.is_empty());
    assert!(terminal.output_token_logprobs.is_empty());
    assert!(terminal.output_token_cumulative_probs.is_empty());
    assert!(terminal.output_full_vocab_topk.is_empty());
    assert_eq!(next(&mut stream).await, None);
}

#[tokio::test]
async fn abort_engine_keeps_the_stream_attached_for_the_engine_finish() {
    let (client, mut engines) = connect_silent(1).await;
    assert!(!client.abort_engine("missing").await.unwrap());
    let mut stream = client.generate(request("r", None)).await.unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    let first = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(first.output_ids, [1]);
    assert_eq!(first.finish_reason, None);
    assert!(client.abort_engine("r").await.unwrap());
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["r".into()])
    );
    // A successful send does not fabricate a terminal or release admission.
    assert_eq!(client.in_flight(), [1]);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), stream.next())
            .await
            .is_err()
    );
    // Already-generated tail output remains deliverable after the wire abort.
    engines[0].output("r", 2, None).await;
    let tail = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(tail.output_ids, [2]);
    assert_eq!(tail.finish_reason, None);
    engines[0].output("r", 3, Some("abort")).await;
    let terminal = next(&mut stream).await.unwrap().unwrap();
    assert!(terminal.output_ids.is_empty());
    assert_eq!(terminal.finish_reason.as_deref(), Some("abort"));
    assert_eq!(terminal.completion_tokens, 3);
    assert_eq!(next(&mut stream).await, None);
    assert_eq!(client.in_flight(), [0]);
    assert!(!client.abort_engine("r").await.unwrap());
}

#[tokio::test]
async fn abort_engine_silent_retirement_releases_admission_when_the_drain_expires() {
    let (client, mut engines) = connect_silent(1).await;
    let mut stream = client.generate(request("r", None)).await.unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    assert_eq!(next(&mut stream).await.unwrap().unwrap().output_ids, [1]);
    assert!(client.abort_engine("r").await.unwrap());
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["r".into()])
    );
    // Native retirement can be silent; no terminal or final usage is promised.
    assert!(
        tokio::time::timeout(Duration::from_millis(50), stream.next())
            .await
            .is_err()
    );
    assert_eq!(client.in_flight(), [1]);
    drop(stream);
    assert_eq!(client.in_flight(), [0]);
    assert!(!client.abort_engine("r").await.unwrap());
    assert!(
        tokio::time::timeout(Duration::from_millis(100), engines[0].received.recv())
            .await
            .is_err(),
        "dropping an already-aborted stream must not send another wire abort"
    );
}

#[tokio::test]
async fn dropping_the_stream_during_abort_send_sends_only_one_abort() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let (client, mut engines) = connect_silent(1).await;
    let mut stream = client.generate(request("r", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    engines[0].pause_input(true).await;
    let mut blocker = Box::pin(client.generate(TokenizedGenerateReqInput {
        input_ids: Some(vec![i32::MAX; 1_000_000]),
        ..request("blocker", None)
    }));
    assert!(poll_fn(|cx| Poll::Ready(blocker.as_mut().poll(cx)))
        .await
        .is_pending());
    let mut abort = Box::pin(client.abort_engine("r"));
    assert!(poll_fn(|cx| Poll::Ready(abort.as_mut().poll(cx)))
        .await
        .is_pending());

    // Drop while the original abort still owns a blocked socket send.
    drop(stream);
    assert_eq!(client.in_flight(), [1]);
    tokio::task::yield_now().await;
    drop(blocker);
    assert_eq!(client.in_flight(), [0]);
    engines[0].pause_input(false).await;
    assert!(abort.await.unwrap());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if engines[0].next_received().await == EngineRequest::Abort(vec!["r".into()]) {
                break;
            }
        }
    })
    .await
    .expect("the original send must still abort the dropped request");
    assert!(
        tokio::time::timeout(Duration::from_millis(100), async {
            while let Some(message) = engines[0].received.recv().await {
                if message == EngineRequest::Abort(vec!["r".into()]) {
                    return;
                }
            }
        })
        .await
        .is_err(),
        "stream drop must not race the pending send with a second wire abort"
    );
}

#[tokio::test]
async fn abort_engine_unsent_abort_is_retried_when_the_stream_drops() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for (interrupted, drop_first) in [(false, false), (true, false), (false, true), (true, true)] {
        let (client, mut engines) = connect_silent(1).await;
        let mut stream = client.generate(request("r", None)).await.unwrap();
        next(&mut stream).await.unwrap().unwrap();
        assert!(matches!(
            engines[0].next_received().await,
            EngineRequest::Add(_)
        ));
        engines[0].pause_input(true).await;
        // Real socket backpressure prevents the abort send from completing.
        let mut blocker = Box::pin(client.generate(TokenizedGenerateReqInput {
            input_ids: Some(vec![i32::MAX; 1_000_000]),
            ..request("blocker", None)
        }));
        assert!(poll_fn(|cx| Poll::Ready(blocker.as_mut().poll(cx)))
            .await
            .is_pending());
        let mut abort = Box::pin(client.abort_engine("r"));
        assert!(poll_fn(|cx| Poll::Ready(abort.as_mut().poll(cx)))
            .await
            .is_pending());
        let mut stream = Some(stream);
        if drop_first {
            drop(stream.take());
            assert_eq!(client.in_flight(), [1]);
            tokio::task::yield_now().await;
        }
        if interrupted {
            drop(abort);
        } else {
            assert!(matches!(abort.await, Err(Error::SendTimeout { .. })));
        }
        assert_eq!(client.in_flight(), [if drop_first { 1 } else { 2 }]);
        drop(stream);
        assert_eq!(client.in_flight(), [1]);
        drop(blocker);
        assert_eq!(client.in_flight(), [0]);
        engines[0].pause_input(false).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if engines[0].next_received().await == EngineRequest::Abort(vec!["r".into()]) {
                    break;
                }
            }
        })
        .await
        .expect("stream drop must abort a request whose abort send did not complete");
    }
}

#[tokio::test]
async fn abort_before_the_first_output_reports_the_submitted_prompt_length() {
    let (client, _engines) = connect_silent(1).await;
    let stream = client.generate(request("r", Some(0))).await.unwrap();
    assert!(client.abort("r").await.unwrap());
    let chunks = collect(stream).await;
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(chunks[0].prompt_tokens, 3);
    assert_eq!(chunks[0].completion_tokens, 0);
    assert!(chunks[0].output_ids.is_empty());
    assert!(chunks[0].output_full_vocab_topk.is_empty());
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn concurrent_cancels_produce_one_result_after_queued_outputs() {
    let (client, _engines) = connect_silent(1).await;
    let mut stream = client.generate(request("r", None)).await.unwrap();
    // A real output is queued before cancellation, but need not be consumed.
    collect(client.generate(request("barrier", Some(1))).await.unwrap()).await;
    let (a, b) = tokio::join!(client.cancel("r"), client.cancel("r"));
    assert_ne!(a.unwrap(), b.unwrap());
    assert_eq!(next(&mut stream).await.unwrap().unwrap().output_ids, [1]);
    let mut cancellations = 0;
    while let Some(item) = next(&mut stream).await {
        match item {
            Ok(chunk) => assert_eq!(chunk.finish_reason, None),
            Err(StreamError::Cancelled) => cancellations += 1,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(cancellations, 1);
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn dropping_send_futures_preserves_their_respective_owners() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let (client, engines) = connect_silent(2).await;
    let mut stream = client.generate(request("r", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    engines[0].pause_input(true).await;

    // Hold the actual socket's send queue with a message larger than its
    // buffer. No fake send result or scheduling sleep determines the race.
    let large = TokenizedGenerateReqInput {
        data_parallel_rank: Some(0),
        input_ids: Some(vec![i32::MAX; 1_000_000]),
        ..request("interrupted", None)
    };
    let mut submission = Box::pin(client.generate(large));
    assert!(poll_fn(|cx| Poll::Ready(submission.as_mut().poll(cx)))
        .await
        .is_pending());
    assert_eq!(client.in_flight(), [2, 0]);
    let mut cancel = Box::pin(client.cancel("r"));
    assert!(poll_fn(|cx| Poll::Ready(cancel.as_mut().poll(cx)))
        .await
        .is_pending());
    drop(cancel);
    assert_eq!(client.in_flight(), [2, 0]);
    drop(submission);
    assert_eq!(client.in_flight(), [1, 0]);
    engines[0].pause_input(false).await;

    // A cancelled send may have partially reached the engine. Its stream
    // remains attached, and a genuine terminal output still belongs to it.
    engines[0].output("r", 2, Some("length")).await;
    assert_eq!(
        collect(stream).await[0].finish_reason.as_deref(),
        Some("length")
    );
    let survivor = TokenizedGenerateReqInput {
        data_parallel_rank: Some(1),
        ..request("survivor", Some(2))
    };
    assert_eq!(
        tokens(&collect(client.generate(survivor).await.unwrap()).await),
        [1001, 1002]
    );
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn a_finish_during_abort_send_preserves_a_later_local_owner() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    for retain_stream in [false, true] {
        let (client, mut engines) = connect_silent(2).await;
        let mut old = client.generate(request("r", None)).await.unwrap();
        next(&mut old).await.unwrap().unwrap();
        engines[0].pause_input(true).await;
        let mut blocker = Box::pin(client.generate(TokenizedGenerateReqInput {
            data_parallel_rank: Some(0),
            input_ids: Some(vec![i32::MAX; 1_000_000]),
            ..request("blocker", None)
        }));
        assert!(poll_fn(|cx| Poll::Ready(blocker.as_mut().poll(cx)))
            .await
            .is_pending());
        let mut abort = Box::pin(async {
            if retain_stream {
                client.abort_engine("r").await
            } else {
                client.abort("r").await
            }
        });
        assert!(poll_fn(|cx| Poll::Ready(abort.as_mut().poll(cx)))
            .await
            .is_pending());

        // Output completion wins while the abort send waits.
        engines[0].output("r", 2, Some("length")).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.in_flight()[0] != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        // Deliberate reuse tests local cleanup only. Put the replacement on a
        // different engine so the old wire abort cannot name its remote owner.
        let mut replacement = Box::pin(client.generate(TokenizedGenerateReqInput {
            data_parallel_rank: Some(1),
            ..request("r", None)
        }));
        let first_poll = poll_fn(|cx| Poll::Ready(replacement.as_mut().poll(cx))).await;
        assert_eq!(client.in_flight(), [1, 1]);
        drop(old); // The abort still keeps the old sender alive.
        assert_eq!(client.in_flight(), [1, 1]);
        drop(blocker);
        engines[0].pause_input(false).await;
        assert!(abort.await.unwrap());
        let mut later = match first_poll {
            Poll::Ready(result) => result.unwrap(),
            Poll::Pending => replacement.await.unwrap(),
        };
        assert_eq!(next(&mut later).await.unwrap().unwrap().output_ids, [1001]);
        assert_eq!(client.in_flight(), [0, 1]);
        assert!(matches!(
            engines[1].next_received().await,
            EngineRequest::Add(_)
        ));
        drop(later);
        assert_eq!(client.in_flight(), [0, 0]);
        assert_eq!(
            engines[1].next_received().await,
            EngineRequest::Abort(vec!["r".into()]),
            "the old send must not mark the replacement admission as already aborted"
        );
    }
}

#[tokio::test]
async fn finish_and_cancel_have_exactly_one_terminal_result() {
    let (client, engines) = connect_silent(1).await;
    for i in 0..20 {
        let rid = format!("race-{i}");
        let mut stream = client.generate(request(&rid, None)).await.unwrap();
        next(&mut stream).await.unwrap().unwrap();
        let (cancelled, ()) = tokio::join!(
            client.cancel(&rid),
            engines[0].output(&rid, 2, Some("length"))
        );
        let terminal = next(&mut stream).await.unwrap();
        if cancelled.unwrap() {
            assert_eq!(terminal, Err(StreamError::Cancelled));
        } else {
            assert_eq!(terminal.unwrap().finish_reason.as_deref(), Some("length"));
        }
        assert_eq!(next(&mut stream).await, None);
        assert!(!client.cancel(&rid).await.unwrap());
    }
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn old_stream_cleanup_cannot_remove_a_later_admission() {
    let (client, mut engines) = connect_silent(1).await;
    let old = client.generate(request("r", None)).await.unwrap();
    assert!(client.cancel("r").await.unwrap());
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["r".into()])
    );
    // The test engine has retired the old request. Deliberately reuse its id
    // to test local ownership; real callers must use fresh wire ids.
    let mut later = client.generate(request("r", None)).await.unwrap();
    next(&mut later).await.unwrap().unwrap();
    drop(old); // Its queued cancellation has not been consumed.
    assert_eq!(client.in_flight(), [1]);
    engines[0].output("r", 2, Some("length")).await;
    assert_eq!(
        next(&mut later)
            .await
            .unwrap()
            .unwrap()
            .finish_reason
            .as_deref(),
        Some("length")
    );
    assert_eq!(next(&mut later).await, None);

    // A finish received by dispatch also precedes the consumer seeing it.
    let finished = client.generate(request("finished", Some(1))).await.unwrap();
    let barrier = client.generate(request("barrier", Some(1))).await.unwrap();
    collect(barrier).await;
    assert!(!client.cancel("finished").await.unwrap());
    let mut replacement = client.generate(request("finished", None)).await.unwrap();
    next(&mut replacement).await.unwrap().unwrap();
    drop(finished);
    assert_eq!(client.in_flight(), [1]);
    engines[0].output("finished", 2, Some("length")).await;
    assert_eq!(collect(replacement).await[0].output_ids, [2]);
}

#[tokio::test]
async fn send_failure_retains_cancel_ownership_and_cleans_failed_submissions() {
    let (client, engines) = connect_silent(2).await;
    let mut stream = client.generate(request("r", None)).await.unwrap();
    let mut survivor = client.generate(request("survivor", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    next(&mut survivor).await.unwrap().unwrap();
    engines[0].disconnect_input().await;
    // Wait for ZMQ's peer bookkeeping, using actual failed sends as evidence.
    tokio::time::timeout(Duration::from_secs(5), async {
        for i in 0.. {
            let probe = TokenizedGenerateReqInput {
                data_parallel_rank: Some(0),
                ..request(&format!("probe-{i}"), None)
            };
            if client.generate(probe).await.is_err() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(matches!(
        client.cancel("r").await,
        Err(Error::Zmq(_)) | Err(Error::SendTimeout { .. })
    ));
    assert!(matches!(
        client.abort("r").await,
        Err(Error::Zmq(_)) | Err(Error::SendTimeout { .. })
    ));
    assert_eq!(client.in_flight(), [1, 1]);
    assert!(matches!(
        client
            .generate(TokenizedGenerateReqInput {
                data_parallel_rank: Some(1),
                ..request("r", None)
            })
            .await,
        Err(Error::DuplicateRequestId(_))
    ));
    // The failed cancel did not replace a stream result or lose its owner.
    engines[0].output("r", 2, Some("length")).await;
    assert_eq!(
        next(&mut stream)
            .await
            .unwrap()
            .unwrap()
            .finish_reason
            .as_deref(),
        Some("length")
    );
    assert_eq!(next(&mut stream).await, None);
    engines[1].output("survivor", 2, Some("length")).await;
    assert_eq!(collect(survivor).await[0].output_ids, [1002]);
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn dropping_a_stream_aborts_the_request() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut stream = client.generate(request("r1", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    drop(stream);
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Add(_)
    ));
    assert_eq!(
        engines[0].next_received().await,
        EngineRequest::Abort(vec!["r1".to_owned()])
    );
    assert_eq!(client.in_flight(), [0]);
    // A later submission uses a fresh wire id.
    collect(client.generate(request("r2", Some(1))).await.unwrap()).await;
}

#[tokio::test]
async fn engine_shutdown_ends_every_stream() {
    let (client, engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut a = client.generate(request("a", None)).await.unwrap();
    let mut b = client.generate(request("b", None)).await.unwrap();
    next(&mut a).await.unwrap().unwrap();
    next(&mut b).await.unwrap().unwrap();

    engines[0].shut_down();
    assert_eq!(next(&mut a).await, Some(Err(StreamError::EngineDead)));
    assert_eq!(next(&mut b).await, Some(Err(StreamError::EngineDead)));
    assert!(next(&mut a).await.is_none());
    assert!(matches!(
        client.generate(request("c", Some(1))).await,
        Err(Error::Unavailable(StreamError::EngineDead))
    ));
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn duplicate_request_ids_are_rejected() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let _running = client.generate(request("r1", None)).await.unwrap();
    assert!(matches!(
        client.generate(request("r1", None)).await,
        Err(Error::DuplicateRequestId(rid)) if rid == "r1"
    ));
}

#[tokio::test]
async fn dropping_the_client_ends_streams() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut stream = client.generate(request("r1", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    drop(client);
    assert_eq!(
        next(&mut stream).await,
        Some(Err(StreamError::ClientClosed))
    );
}

#[tokio::test]
async fn handshake_times_out_naming_missing_engines() {
    let handshake_address = ipc_address("handshake");
    let mut config = config(
        &handshake_address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    );
    config.handshake_timeout = Duration::from_millis(500);
    let client = tokio::spawn(EngineClient::connect(config));
    let _only_one = start(&handshake_address, 0, 0, 2);
    match client.await.unwrap() {
        Err(Error::HandshakeTimeout { stage, pending, .. }) => {
            assert_eq!((stage, pending), ("READY", vec![1]));
        }
        other => panic!("expected a handshake timeout, got {:?}", other.err()),
    }
}

#[tokio::test]
async fn handshake_rejects_a_mismatched_dp_layout() {
    let handshake_address = ipc_address("handshake");
    let client = tokio::spawn(EngineClient::connect(config(
        &handshake_address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    // The engine believes it is rank 0 of 2; the client expects one engine.
    let _engine = start(&handshake_address, 0, 0, 2);
    assert!(matches!(client.await.unwrap(), Err(Error::Handshake(_))));
}

#[tokio::test]
async fn binding_port_zero_reports_the_chosen_port() {
    let listener = ClientListener::bind(ClientConfig {
        handshake_address: "tcp://127.0.0.1:0".to_owned(),
        input_address: "tcp://127.0.0.1:0".to_owned(),
        output_address: "tcp://127.0.0.1:0".to_owned(),
        ..config("unused", 1, Routing::Aggregated(LoadBalance::RoundRobin))
    })
    .await
    .unwrap();
    let address = listener.handshake_address().to_owned();
    let port: u16 = address.rsplit(':').next().unwrap().parse().unwrap();
    assert_ne!(port, 0, "{address}");

    // An engine started after binding finds the client at that address.
    let _engine = start(&address, 0, 0, 1);
    let client = listener.accept().await.unwrap();
    let chunks = collect(client.generate(request("r1", Some(2))).await.unwrap()).await;
    assert_eq!(tokens(&chunks), [1, 2]);
}

#[tokio::test]
async fn a_control_operation_gathers_every_engines_reply() {
    let (client, mut engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    let replies = client.control(flush.clone()).await.unwrap();
    let mut successes: Vec<bool> = replies
        .iter()
        .map(|reply| match reply {
            ControlOutput::FlushCache(output) => output.success,
            other => panic!("unexpected {}", other.tag()),
        })
        .collect();
    successes.sort();
    assert_eq!(successes, [false, true]);
    // Every engine got the operation.
    for engine in &mut engines {
        assert_eq!(
            engine.next_received().await,
            EngineRequest::Control(Box::new(flush.clone()))
        );
    }

    // Operations of different kinds may be out together.
    let paused = ControlRequest::IsSchedulerPaused(IsSchedulerPausedReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    let (a, b) = tokio::join!(client.control(paused.clone()), client.control(flush));
    assert_eq!(a.unwrap().len(), 2);
    assert_eq!(b.unwrap().len(), 2);
}

#[tokio::test]
async fn a_control_operation_fails_when_an_engine_dies() {
    let (client, engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    engines[1].shut_down();
    // Let the client see the shutdown sentinel first.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    assert!(matches!(
        client.control(flush).await,
        Err(Error::Unavailable(StreamError::EngineDead))
    ));
}

fn encode_request(request_id: &str) -> EncodeRequest {
    EncodeRequest {
        rid: None,
        http_worker_ipc: None,
        request_id: request_id.to_owned(),
        bootstrap_host: "10.0.0.9".to_owned(),
        bootstrap_port: 8998,
        bootstrap_room: 41,
        items: Vec::new(),
    }
}

#[tokio::test]
async fn an_encode_server_takes_encode_requests_and_nothing_else() {
    let handshake = ipc_address("encode-hs");
    let listener = ClientListener::bind(config(
        &handshake,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    ))
    .await
    .unwrap();
    let mut engine = common::start_as(&handshake, 0, 0, 1, Role::Encoder);
    let client = listener.accept().await.unwrap();

    client.encode(encode_request("item-0")).await.unwrap();
    assert_eq!(
        engine.next_received().await,
        EngineRequest::Encode(Box::new(encode_request("item-0")))
    );
    let Err(error) = client.generate(request("r0", Some(1))).await else {
        panic!("an encode server takes no generate request");
    };
    assert!(matches!(error, Error::InvalidRequest(_)), "{error}");
    // Nor a control operation, which it would never answer: the call is
    // refused at once instead of waiting for a reply.
    let control = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.control(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })),
    )
    .await
    .expect("refused before any wait");
    assert!(
        matches!(control, Err(Error::InvalidRequest(_))),
        "{control:?}"
    );
}

#[tokio::test]
async fn a_scheduler_takes_no_encode_requests() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let error = client.encode(encode_request("item-0")).await.unwrap_err();
    assert!(matches!(error, Error::InvalidRequest(_)), "{error}");
}

async fn ready_client(instance: &'static str) -> (EngineClient, FakeEngine) {
    let handshake = ipc_address("ready");
    let connect = tokio::spawn(EngineClient::connect(config(
        &handshake,
        1,
        Routing::BootstrapRoom,
    )));
    let engine = common::start_as(&handshake, 0, 0, 1, Role::Ready(instance));
    (connect.await.unwrap().unwrap(), engine)
}

fn ready_request(rid: &str, generation: u64) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        ready_generation: Some(generation),
        ready_reply_route: Some("test-route".into()),
        ready_deadline_unix_ms: Some(u64::MAX),
        bootstrap_room: Some(1),
        ..request(rid, Some(256))
    }
}

fn ready_claim(rid: &str, landing: &str, executor: &str) -> ts_wire::ReadyClaim {
    ts_wire::ReadyClaim {
        rid: rid.into(),
        request_generation: 17,
        landing_id: landing.into(),
        executor_id: executor.into(),
        claim_id: "claim".into(),
        reservation_id: 23,
        residency_id: 19,
        ready_generation: 11,
    }
}

async fn notice(client: &EngineClient, kind: &str, claim: &ts_wire::ReadyClaim) {
    let received = tokio::time::timeout(Duration::from_secs(5), client.next_ready_notice())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(received.kind, kind);
    assert_eq!(&received.claim, claim);
}

async fn local_executor(
    client: &EngineClient,
    engine: &mut FakeEngine,
    claim: &ts_wire::ReadyClaim,
) {
    engine.notice("ClaimConfirmed", claim);
    engine.notice("ExecutorHello", claim);
    notice(client, "ClaimConfirmed", claim).await;
    notice(client, "ExecutorHello", claim).await;
    assert!(client
        .accept_executor(0, claim.clone())
        .await
        .unwrap()
        .is_none());
    assert_eq!(
        engine.next_received().await,
        EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
    );
}

#[tokio::test]
async fn local_ready_requires_source_confirmation_and_gates_early_output() {
    let (client, mut engine) = ready_client("landing").await;
    let claim = ready_claim("local", "landing", "landing");
    let stream = client.generate(ready_request("local", 17)).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Add(_)
    ));
    assert!(matches!(
        client.accept_executor(0, claim.clone()).await,
        Err(Error::InvalidRequest(_))
    ));
    engine.ready_token(&claim, 99, None);
    local_executor(&client, &mut engine, &claim).await;
    engine.ready_token(&claim, 2, Some("length"));
    let chunks = collect(stream).await;
    assert_eq!(tokens(&chunks), [2]);
    assert_eq!(chunks[0].completion_tokens, 2);
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn remote_bind_moves_output_and_released_stage_cannot_abort_a_new_generation() {
    let (landing, mut source) = ready_client("source").await;
    let (executor, mut target) = ready_client("target").await;
    let claim = ready_claim("moved", "source", "target");
    let old = landing.generate(ready_request("moved", 17)).await.unwrap();
    assert!(matches!(
        source.next_received().await,
        EngineRequest::Add(_)
    ));

    target.notice("ExecutorHello", &claim);
    source.notice("ClaimConfirmed", &claim);
    notice(&executor, "ExecutorHello", &claim).await;
    notice(&landing, "ClaimConfirmed", &claim).await;
    let stream = executor
        .accept_executor(0, claim.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        target.next_received().await,
        EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
    );
    assert_eq!(executor.in_flight(), [1]);
    let mut stale = claim.clone();
    stale.reservation_id += 1;
    source.notice("LandingReleased", &stale);
    notice(&landing, "LandingReleased", &stale).await;
    assert_eq!(landing.in_flight(), [1]);
    source.notice("LandingReleased", &claim);
    notice(&landing, "LandingReleased", &claim).await;
    assert_eq!(landing.in_flight(), [0]);

    let fresh = landing.generate(ready_request("moved", 18)).await.unwrap();
    assert!(matches!(
        source.next_received().await,
        EngineRequest::Add(_)
    ));
    drop(old);
    assert_eq!(landing.in_flight(), [1]);
    target.ready_token(&claim, 2, Some("length"));
    assert_eq!(tokens(&collect(stream).await), [2]);
    assert_eq!(executor.in_flight(), [0]);
    // The control reply fences every earlier message on the source socket.
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    landing.control(flush).await.unwrap();
    assert!(matches!(
        source.next_received().await,
        EngineRequest::Control(_)
    ));
    drop(fresh);
}

#[tokio::test]
async fn failed_ready_output_reaches_streams_and_notice_waiters_over_the_input_socket() {
    let (client, mut engine) = ready_client("worker").await;
    let mut stream = client.generate(ready_request("waiting", 17)).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Add(_)
    ));
    let cause = ts_wire::frames::ReadyOutputFailure::Overloaded;
    engine.fail_output(cause);
    let expected = StreamError::ReadyOutputRoute {
        engine_index: 0,
        cause,
    };
    assert_eq!(next(&mut stream).await, Some(Err(expected.clone())));
    assert!(
        matches!(client.next_ready_notice().await, Err(Error::Unavailable(reason)) if reason == expected)
    );
    assert!(
        matches!(client.generate(ready_request("next", 18)).await, Err(Error::Unavailable(reason)) if reason == expected)
    );
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn slow_ready_consumer_aborts_only_its_request() {
    let (client, mut engine) = ready_client("worker").await;
    let mut slow = client.generate(ready_request("slow", 17)).await.unwrap();
    let healthy = client.generate(ready_request("healthy", 17)).await.unwrap();
    for _ in 0..2 {
        assert!(matches!(
            engine.next_received().await,
            EngineRequest::Add(_)
        ));
    }
    local_executor(
        &client,
        &mut engine,
        &ready_claim("slow", "worker", "worker"),
    )
    .await;
    local_executor(
        &client,
        &mut engine,
        &ready_claim("healthy", "worker", "worker"),
    )
    .await;
    for seq in 2..=66 {
        engine.ready_token(&ready_claim("slow", "worker", "worker"), seq, None);
    }
    assert_eq!(
        engine.next_received().await,
        cancel("slow", 17, Some(ready_claim("slow", "worker", "worker")))
    );
    assert_eq!(client.in_flight(), [1]);
    engine.ready_token(
        &ready_claim("healthy", "worker", "worker"),
        2,
        Some("length"),
    );
    assert_eq!(tokens(&collect(healthy).await), [2]);
    for seq in 2..=65 {
        let output = next(&mut slow).await.unwrap().unwrap();
        assert_eq!(output.output_ids, [seq]);
    }
    assert_eq!(
        next(&mut slow).await,
        Some(Err(StreamError::ReadyOutputBackpressure))
    );
    assert!(next(&mut slow).await.is_none());
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn ready_pause_and_resume_leave_existing_output_stream_open() {
    let (client, mut engine) = ready_client("worker").await;
    let running = client.generate(ready_request("running", 17)).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Add(_)
    ));
    local_executor(
        &client,
        &mut engine,
        &ready_claim("running", "worker", "worker"),
    )
    .await;
    for paused in [true, false] {
        client.set_ready_paused(paused).await.unwrap();
        assert_eq!(
            engine.next_received().await,
            EngineRequest::ReadyPause(paused)
        );
        assert_eq!(client.in_flight(), [1]);
    }
    engine.ready_token(
        &ready_claim("running", "worker", "worker"),
        2,
        Some("length"),
    );
    assert_eq!(tokens(&collect(running).await), [2]);
}

#[tokio::test]
async fn legacy_landing_rejects_ready_without_enrolling_a_request() {
    let (client, mut engines) = connect(1, Routing::BootstrapRoom).await;
    assert!(matches!(
        client.generate(ready_request("legacy", 17)).await,
        Err(Error::InvalidRequest(_))
    ));
    assert!(client.set_ready_paused(true).await.is_err());
    assert_eq!(client.in_flight(), [0]);
    let flush = ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    client.control(flush).await.unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::Control(_)
    ));
}

#[tokio::test]
async fn ready_output_rejects_stale_bindings_and_fails_a_gap() {
    let (client, mut engine) = ready_client("worker").await;
    let claim = ready_claim("reused", "worker", "worker");
    let mut stream = client.generate(ready_request("reused", 17)).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Add(_)
    ));
    local_executor(&client, &mut engine, &claim).await;
    let mut stale = claim.clone();
    stale.request_generation = 16;
    engine.ready_token(&stale, 2, Some("length"));
    stale = claim.clone();
    stale.reservation_id += 1;
    engine.ready_token(&stale, 2, Some("length"));
    engine.ready_token(&claim, 2, None);
    engine.ready_token(&claim, 2, None);
    engine.ready_token(&claim, 4, Some("length"));
    let first = next(&mut stream).await.unwrap().unwrap();
    assert_eq!(first.output_ids, [2]);
    assert_eq!(first.ready_output.unwrap().claim, Some(claim));
    assert_eq!(
        next(&mut stream).await,
        Some(Err(StreamError::ReadyOutputSequence))
    );
    assert!(next(&mut stream).await.is_none());
    assert_eq!(
        engine.next_received().await,
        cancel(
            "reused",
            17,
            Some(ready_claim("reused", "worker", "worker"))
        )
    );
    assert_eq!(client.in_flight(), [0]);
}

fn cancel(rid: &str, generation: u64, claim: Option<ts_wire::ReadyClaim>) -> EngineRequest {
    EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
        rid: rid.into(),
        request_generation: generation,
        claim,
    }))
}

#[tokio::test]
async fn ready_cancellation_names_the_attempt_before_claim_and_executor_after_binding() {
    let (client, mut engine) = ready_client("target").await;
    let stream = client.generate(ready_request("r", 4)).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Add(_)
    ));
    drop(stream);
    assert_eq!(engine.next_received().await, cancel("r", 4, None));

    let claim = ready_claim("r", "source", "target");
    engine.notice("ExecutorHello", &claim);
    notice(&client, "ExecutorHello", &claim).await;
    let mut imported = client
        .accept_executor(0, claim.clone())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        engine.next_received().await,
        EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
    );
    assert!(client.abort("r").await.unwrap());
    assert_eq!(
        engine.next_received().await,
        cancel("r", 17, Some(claim.clone()))
    );
    // The main client abort API now also ends the local stream. The Ready
    // cancellation still carries the exact executor claim on the wire.
    assert!(next(&mut imported)
        .await
        .unwrap()
        .unwrap()
        .finish_reason
        .is_some());
    assert!(next(&mut imported).await.is_none());
    assert_eq!(client.in_flight(), [0]);
}

async fn ready_dp_client() -> (EngineClient, FakeEngine, FakeEngine) {
    let handshake = ipc_address("ready-dp");
    let connect = tokio::spawn(EngineClient::connect(config(
        &handshake,
        2,
        Routing::BootstrapRoom,
    )));
    let source = common::start_as(&handshake, 0, 0, 2, Role::Ready("source"));
    let target = common::start_as(&handshake, 1, 1, 2, Role::Ready("target"));
    (connect.await.unwrap().unwrap(), source, target)
}

async fn ready_dp_claim(
    client: &EngineClient,
    source: &mut FakeEngine,
    target: &FakeEngine,
    rid: &str,
) -> (ts_wire::ReadyClaim, RequestStream) {
    let claim = ready_claim(rid, "source", "target");
    let mut req = ready_request(rid, 17);
    req.data_parallel_rank = Some(0);
    let stage = client.generate(req).await.unwrap();
    assert!(matches!(
        source.next_received().await,
        EngineRequest::Add(_)
    ));
    target.notice("ExecutorHello", &claim);
    notice(client, "ExecutorHello", &claim).await;
    assert!(client.accept_executor(1, claim.clone()).await.is_err());
    target.notice("ClaimConfirmed", &claim);
    target.notice("Fence", &claim);
    notice(client, "Fence", &claim).await;
    assert!(client.accept_executor(1, claim.clone()).await.is_err());
    source.notice("ClaimConfirmed", &claim);
    notice(client, "ClaimConfirmed", &claim).await;
    (claim, stage)
}

#[tokio::test]
async fn shared_client_separates_landing_and_executor_and_routes_immediate_output() {
    let (client, mut source, mut target) = ready_dp_client().await;
    let (claim, old) = ready_dp_claim(&client, &mut source, &target, "move").await;
    let accept = client.accept_executor(1, claim.clone());
    let send = async {
        assert_eq!(
            target.next_received().await,
            EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
        );
        target.ready_token(&claim, 2, None);
    };
    let (bound, ()) = tokio::join!(accept, send);
    let mut output = bound.unwrap().unwrap();
    assert_eq!(client.in_flight(), [1, 1]);
    assert_eq!(next(&mut output).await.unwrap().unwrap().output_ids, [1002]);
    // A stale source terminal cannot retire this generation's submission.
    let mut stale = claim.clone();
    stale.reservation_id += 1;
    source.unbound_ready_abort(&claim);
    source.notice("LandingReleased", &stale);
    notice(&client, "LandingReleased", &stale).await;
    assert_eq!(client.in_flight(), [1, 1]);
    drop(old);
    assert_eq!(client.in_flight(), [1, 1]);
    source.notice("LandingReleased", &claim);
    notice(&client, "LandingReleased", &claim).await;
    assert_eq!(client.in_flight(), [0, 1]);
    assert!(client
        .accept_executor(1, claim.clone())
        .await
        .unwrap()
        .is_none());
    assert_eq!(
        target.next_received().await,
        EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
    );
    target.ready_token(&claim, 3, Some("length"));
    assert_eq!(tokens(&collect(output).await), [1003]);
    assert_eq!(client.in_flight(), [0, 0]);
    assert!(client.accept_executor(1, claim).await.is_err());
    client
        .control(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        }))
        .await
        .unwrap();
    assert!(matches!(
        source.next_received().await,
        EngineRequest::Control(_)
    ));
    assert!(matches!(
        target.next_received().await,
        EngineRequest::Control(_)
    ));
}

#[tokio::test]
async fn shared_client_aborts_both_stages_and_fails_only_the_matching_claim() {
    let (client, mut source, mut target) = ready_dp_client().await;
    let (claim, mut stage) = ready_dp_claim(&client, &mut source, &target, "cancel-both").await;
    let mut result = client
        .accept_executor(1, claim.clone())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        target.next_received().await,
        EngineRequest::ExecutorAccepted(_)
    ));
    assert!(!client.abort_ready_attempt(&claim.rid, 16).await.unwrap());
    assert!(client.abort_ready_attempt(&claim.rid, 17).await.unwrap());
    for endpoint in [&mut target, &mut source] {
        assert_eq!(
            endpoint.next_received().await,
            cancel(&claim.rid, 17, Some(claim.clone()))
        );
    }
    assert!(client.accept_executor(1, claim.clone()).await.is_err());
    let mut stale = claim.clone();
    stale.request_generation -= 1;
    source.notice("Failed", &stale);
    notice(&client, "Failed", &stale).await;
    assert_eq!(client.in_flight(), [1, 1]);
    source.notice("Failed", &claim);
    notice(&client, "Failed", &claim).await;
    assert_eq!(
        next(&mut stage).await,
        Some(Err(StreamError::ReadyHandoffFailed))
    );
    assert_eq!(
        next(&mut result).await,
        Some(Err(StreamError::ReadyHandoffFailed))
    );
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn shared_client_close_retires_both_stage_registrations() {
    let (client, mut source, mut target) = ready_dp_client().await;
    let (claim, mut stage) = ready_dp_claim(&client, &mut source, &target, "close-both").await;
    let mut result = client
        .accept_executor(1, claim.clone())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        target.next_received().await,
        EngineRequest::ExecutorAccepted(_)
    ));
    target.shut_down();
    assert_eq!(next(&mut stage).await, Some(Err(StreamError::EngineDead)));
    assert_eq!(next(&mut result).await, Some(Err(StreamError::EngineDead)));
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn ready_load_requires_live_incarnation_new_version_and_source_freshness() {
    use std::time::{SystemTime, UNIX_EPOCH};
    use ts_wire::output::{ReadyLoadCounts, ReadyLoadReport};
    let (client, source, target) = ready_dp_client().await;
    let claim = ready_claim("load-fence", "source", "target");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let report = |id: &str, ver, stamp| ReadyLoadReport {
        instance_id: id.to_owned(),
        report_version: ver,
        observed_at_unix_ms: stamp,
        counts: ReadyLoadCounts {
            landing_cleanup: (id == "source") as u64,
            import_preparing: (id == "target") as u64,
            executor_owned: 0,
            ..Default::default()
        },
    };
    // Fence each producer's PUSH, which is independent of the other producer.
    source.load_report(Some(report("source", 8, now)), 0);
    source.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    target.load_report(Some(report("target", 2, now - 10_000)), 0);
    target.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    assert!(client.fresh_loads(Duration::from_secs(3)).is_empty());
    target.load_report(Some(report("target", 3, now)), 0);
    target.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    let valid = client.fresh_loads(Duration::from_secs(3));
    assert_eq!(valid.len(), 2);
    assert_eq!(
        valid[0]
            .1
            .ready_load
            .as_ref()
            .unwrap()
            .counts
            .landing_cleanup,
        1
    );
    assert_eq!(
        valid[1]
            .1
            .ready_load
            .as_ref()
            .unwrap()
            .counts
            .import_preparing,
        1
    );
    for invalid in [
        None,
        Some(report("retired", 999, now)),
        Some(report("source", 7, now)),
        Some(report("source", 8, now)),
    ] {
        source.load_report(invalid, 85);
    }
    source.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    assert_eq!(client.fresh_loads(Duration::from_secs(3)), valid);
    // Source clocks may be corrected backwards. A valid higher version after
    // the correction must recover freshness without waiting for wall time to catch up.
    source.load_report(Some(report("source", 9, now + 120_000)), 0);
    source.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    assert!(client.fresh_loads(Duration::from_secs(3)).is_empty());
    source.load_report(Some(report("source", 10, now)), 0);
    source.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    let mut accepted = report("target", 4, now);
    accepted.counts.import_preparing = 0;
    accepted.counts.executor_owned = 1;
    target.load_report(Some(accepted.clone()), 1);
    target.notice("LoadFence", &claim);
    notice(&client, "LoadFence", &claim).await;
    let latest = client.fresh_loads(Duration::from_secs(3));
    assert_eq!(latest[1].1.num_running, 1);
    assert_eq!(latest[1].1.ready_load.as_ref(), Some(&accepted));
}

fn milestone(
    claim: &ts_wire::ReadyClaim,
    stage: &str,
    version: u64,
    observer: &str,
    outcome: Option<&str>,
) -> ts_wire::ReadyNotice {
    ts_wire::ReadyNotice {
        kind: "Migration".into(),
        producer_engine_index: None,
        retirement_nonce: None,
        claim: claim.clone(),
        reply_route: "test-route".into(),
        prefix_end_seq: 1,
        migration: Some(ts_wire::ReadyMigration {
            version: 1,
            stages: vec![ts_wire::ReadyMigrationStage {
                stage: stage.into(),
                version,
                observer_id: observer.into(),
                observed_at_unix_ms: 800 + version,
                outcome: outcome.map(str::to_owned),
                failure_stage: outcome
                    .filter(|v| *v != "success")
                    .map(|_| "Handoff".into()),
            }],
        }),
    }
}

#[tokio::test]
async fn migration_record_merges_two_services_without_recounting_or_replacing_milestones() {
    let (landing, source) = ready_client("source").await;
    let (executor, target) = ready_client("target").await;
    let claim = ready_claim("migrate", "source", "target");
    let d1 = milestone(&claim, "ClaimConfirmed", 1, "source", None);
    let released = milestone(&claim, "LandingReleased", 4, "source", None);
    let imported = milestone(&claim, "Imported", 2, "target", None);
    let done = milestone(&claim, "Completed", 6, "target", Some("success"));
    // The executor completes before the landing release reaches the frontend.
    target.ready_notice(done.clone());
    target.ready_notice(done.clone());
    target.ready_notice(imported);
    source.ready_notice(d1.clone());
    source.ready_notice(released.clone());
    let mut conflict = d1.clone();
    conflict.migration.as_mut().unwrap().stages[0].observed_at_unix_ms += 1;
    source.ready_notice(conflict);
    for (client, engine) in [(&executor, &target), (&landing, &source)] {
        engine.notice("Fence", &claim);
        for _ in 0..3 {
            notice(client, "Migration", &claim).await;
        }
        notice(client, "Fence", &claim).await;
    }
    let record = landing
        .migration_record(&claim, Some(&executor))
        .unwrap()
        .unwrap();
    assert_eq!(record.claim, claim);
    let stages = record.migration.unwrap().stages;
    assert_eq!(
        stages.iter().map(|s| s.version).collect::<Vec<_>>(),
        [1, 2, 4, 6]
    );
    assert_eq!(stages[0].observed_at_unix_ms, 801);
    assert_eq!(stages[3].outcome.as_deref(), Some("success"));
    assert_eq!(landing.in_flight(), [0]);
    assert_eq!(executor.in_flight(), [0]);
    let mut stale = claim.clone();
    stale.reservation_id += 1;
    // A source connection cannot add an observation from a retired/unregistered executor.
    source.ready_notice(milestone(&stale, "Completed", 6, "target", Some("success")));
    source.notice("Fence", &stale);
    notice(&landing, "Fence", &stale).await;
    assert!(landing
        .migration_record(&stale, Some(&executor))
        .unwrap()
        .is_none());
    assert_eq!(
        executor
            .migration_record(&claim, Some(&landing))
            .unwrap()
            .unwrap()
            .migration
            .unwrap()
            .stages,
        stages
    );
}

#[tokio::test]
async fn migration_observer_must_match_the_registered_reporting_engine() {
    let (client, source, target) = ready_dp_client().await;
    let claim = ready_claim("producer-binding", "source", "target");
    let done = milestone(&claim, "Completed", 6, "target", Some("success"));
    source.ready_notice(done.clone());
    source.notice("Fence", &claim);
    notice(&client, "Fence", &claim).await;
    assert!(client.migration_record(&claim, None).unwrap().is_none());
    target.ready_notice(done);
    notice(&client, "Migration", &claim).await;
    source.ready_notice(milestone(&claim, "LandingReleased", 4, "source", None));
    notice(&client, "Migration", &claim).await;
    let record = client.migration_record(&claim, None).unwrap().unwrap();
    assert_eq!(record.producer_engine_index, None);
    assert_eq!(
        record
            .migration
            .unwrap()
            .stages
            .into_iter()
            .map(|s| s.version)
            .collect::<Vec<_>>(),
        [4, 6]
    );
}

#[tokio::test]
async fn an_unbound_executor_can_be_cancelled_only_on_its_exact_target() {
    let (client, _source, mut target) = ready_dp_client().await;
    let claim = ready_claim("unaccepted", "source", "target");
    assert!(client.cancel_executor(0, &claim).await.is_err());
    client.cancel_executor(1, &claim).await.unwrap();
    assert_eq!(
        target.next_received().await,
        cancel("unaccepted", claim.request_generation, Some(claim))
    );
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mutating_broadcasts_have_one_order_on_every_dp_engine() {
    let (client, mut engines) = connect(8, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let client = std::sync::Arc::new(client);
    for _ in 0..32 {
        let drain = client.clone();
        let flush = client.clone();
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
        let other = barrier.clone();
        let drain = tokio::spawn(async move {
            barrier.wait().await;
            drain.drain().await
        });
        let flush = tokio::spawn(async move {
            other.wait().await;
            flush
                .control(ControlRequest::FlushCache(FlushCacheReqInput {
                    rid: None,
                    http_worker_ipc: None,
                }))
                .await
        });
        assert_eq!(drain.await.unwrap().unwrap().len(), engines.len());
        assert_eq!(flush.await.unwrap().unwrap().len(), engines.len());
        let mut order = Vec::new();
        for engine in &mut engines {
            let mut received = Vec::new();
            for _ in 0..2 {
                let EngineRequest::Control(request) = engine.next_received().await else {
                    panic!("expected control")
                };
                received.push(request.tag());
            }
            if order.is_empty() {
                order = received;
            } else {
                assert_eq!(received, order);
            }
        }
    }
}

#[tokio::test]
async fn a_pending_drain_does_not_hold_the_broadcast_lock_while_awaiting_ack() {
    let handshake = ipc_address("pending-drain");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &handshake,
        2,
        Routing::BootstrapRoom,
    )));
    let mut engines = vec![
        common::start_as(&handshake, 0, 0, 2, Role::Ready("drain-dp0")),
        common::start_as(&handshake, 1, 1, 2, Role::Ready("drain-dp1")),
    ];
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let draining = client.clone();
    let drain = tokio::spawn(async move { draining.drain().await });
    for engine in &mut engines {
        assert!(
            matches!(engine.next_received().await, EngineRequest::Control(request) if matches!(*request, ControlRequest::Drain(_)))
        );
    }
    assert!(!drain.is_finished());
    let query = client.control(ControlRequest::IsSchedulerPaused(
        IsSchedulerPausedReqInput {
            rid: None,
            http_worker_ipc: None,
        },
    ));
    let mutation = client.control(ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    }));
    let (query, mutation) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(query, mutation)
    })
    .await
    .unwrap();
    assert_eq!(query.unwrap().len(), 2);
    assert_eq!(mutation.unwrap().len(), 2);
    assert!(!drain.is_finished());
    for engine in &engines {
        engine.control_reply(ControlOutput::Drain(ts_wire::control::DrainReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
            message: String::new(),
        }));
    }
    assert_eq!(drain.await.unwrap().unwrap().len(), 2);
}

#[tokio::test]
async fn cancelling_the_drain_ack_wait_keeps_the_control_route_available() {
    let (client, mut engine) = ready_client("cancelled-drain-ack").await;
    let client = std::sync::Arc::new(client);
    let draining = client.clone();
    let drain = tokio::spawn(async move { draining.drain().await });
    assert!(
        matches!(engine.next_received().await, EngineRequest::Control(request) if matches!(*request, ControlRequest::Drain(_)))
    );
    drain.abort();
    assert!(drain.await.unwrap_err().is_cancelled());
    let replies = client
        .control(ControlRequest::IsSchedulerPaused(
            IsSchedulerPausedReqInput {
                rid: None,
                http_worker_ipc: None,
            },
        ))
        .await
        .unwrap();
    assert_eq!(replies.len(), 1);
    engine.control_reply(ControlOutput::Drain(ts_wire::control::DrainReqOutput {
        rid: None,
        http_worker_ipc: None,
        success: true,
        message: String::new(),
    }));
    let replies = client
        .control(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        }))
        .await
        .unwrap();
    assert_eq!(replies.len(), 1);
}

#[tokio::test]
async fn atomic_admission_requires_an_authoritative_reply_and_preserves_early_outputs() {
    let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    assert!(client.supports_try_add());
    let mut engines = engines;
    let attempt = client.try_generate(request("atomic", Some(1)));
    tokio::pin!(attempt);
    tokio::select! {
        result = &mut attempt => panic!("returned before native ACK: {}", result.is_ok()),
        received = engines[0].received.recv() => assert!(matches!(received, Some(EngineRequest::TryAdd(_)))),
    }
    engines[0].token("atomic", Some("length"));
    engines[0].admission_reply("atomic", "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = attempt.await.unwrap() else {
        panic!("accepted")
    };
    assert_eq!(collect(stream).await.len(), 1);
    assert_eq!(client.in_flight(), vec![0]);
}

#[tokio::test]
async fn atomic_busy_leaves_no_stream_or_abort_and_can_be_requeued() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let attempt = client.try_generate(request("busy", Some(1)));
    tokio::pin!(attempt);
    tokio::select! {
        _ = &mut attempt => panic!("no native ACK"),
        _ = engines[0].received.recv() => {},
    }
    engines[0].admission_reply("busy", "busy");
    assert!(matches!(
        attempt.await.unwrap(),
        ts_client::AdmissionResult::Busy
    ));
    assert_eq!(client.in_flight(), vec![0]);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), engines[0].received.recv())
            .await
            .is_err()
    );
    let retry = client.try_generate(request("busy", Some(1)));
    tokio::pin!(retry);
    tokio::select! {
        _ = &mut retry => panic!("no native ACK"),
        received = engines[0].received.recv() => assert!(matches!(received, Some(EngineRequest::TryAdd(_)))),
    }
    engines[0].admission_reply("busy", "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = retry.await.unwrap() else {
        panic!("accepted")
    };
    drop(stream);
    assert!(
        matches!(engines[0].received.recv().await, Some(EngineRequest::Abort(rids)) if rids == ["busy"])
    );
}

#[tokio::test]
async fn cancelling_unknown_atomic_admission_aborts_the_original_identity() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    {
        let attempt = client.try_generate(request("uncertain", Some(1)));
        tokio::pin!(attempt);
        tokio::select! {
            _ = &mut attempt => panic!("no native ACK"),
            received = engines[0].received.recv() => assert!(matches!(received, Some(EngineRequest::TryAdd(_)))),
        }
    }
    assert!(
        matches!(engines[0].received.recv().await, Some(EngineRequest::Abort(rids)) if rids == ["uncertain"])
    );
    assert_eq!(client.in_flight(), vec![0]);
}

#[tokio::test]
async fn lost_atomic_ack_is_uncertain_not_busy() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let attempt = client.try_generate(request("lost", Some(1)));
    tokio::pin!(attempt);
    tokio::select! {
        _ = &mut attempt => panic!("no native ACK"),
        _ = engines[0].received.recv() => {},
    }
    engines[0].shut_down();
    assert!(matches!(attempt.await, Err(Error::AdmissionUncertain { rid, .. }) if rid == "lost"));
}

#[tokio::test]
async fn atomic_admission_does_not_fallback_on_an_old_engine() {
    incompatible_atomic_peer_is_refused(Role::LegacyScheduler).await;
}

#[tokio::test]
async fn atomic_admission_refuses_uncorrelated_v1_capability() {
    incompatible_atomic_peer_is_refused(Role::UncorrelatedScheduler).await;
}

#[tokio::test]
async fn atomic_admission_refuses_nonce_free_request_layout() {
    incompatible_atomic_peer_is_refused(Role::AtomicWithoutNonce("TryAddReqInput")).await;
}

#[tokio::test]
async fn atomic_admission_refuses_nonce_free_reply_layout() {
    incompatible_atomic_peer_is_refused(Role::AtomicWithoutNonce("AdmissionReply")).await;
}

async fn incompatible_atomic_peer_is_refused(role: Role) {
    let address = ipc_address("old-native");
    let listener = ClientListener::bind(config(
        &address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    ))
    .await
    .unwrap();
    let mut engine = common::start_as(listener.handshake_address(), 0, 0, 1, role);
    let client = listener.accept().await.unwrap();
    assert!(!client.supports_try_add());
    assert!(matches!(
        client.begin_try_generate(request("old", Some(1))).await,
        Err(Error::InvalidRequest(_))
    ));
    assert_eq!(client.in_flight(), vec![0]);
    // The ordinary control reply is a socket FIFO barrier: no TryAdd may have
    // been sent before it, even when the caller skips supports_try_add().
    client
        .control(ControlRequest::IsSchedulerPaused(
            IsSchedulerPausedReqInput {
                rid: None,
                http_worker_ipc: None,
            },
        ))
        .await
        .unwrap();
    assert!(matches!(
        engine.received.recv().await,
        Some(EngineRequest::Control(control))
            if matches!(*control, ControlRequest::IsSchedulerPaused(_))
    ));
    assert!(engine.received.try_recv().is_err());
}

#[tokio::test]
async fn atomic_admission_capability_requires_every_registered_rank() {
    let address = ipc_address("mixed-native");
    let listener = ClientListener::bind(config(
        &address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    ))
    .await
    .unwrap();
    let _upgraded = common::start_as(listener.handshake_address(), 0, 0, 2, Role::Scheduler);
    let _old = common::start_as(listener.handshake_address(), 1, 1, 2, Role::LegacyScheduler);
    let client = listener.accept().await.unwrap();
    assert!(!client.supports_try_add());
    let mut pinned = request("pinned-upgraded", Some(1));
    pinned.data_parallel_rank = Some(0);
    assert!(matches!(
        client.try_generate(pinned).await,
        Err(Error::InvalidRequest(_))
    ));
    assert_eq!(client.in_flight(), vec![0, 0]);
}

#[tokio::test]
async fn pending_atomic_ack_allows_other_rank_send_and_ordered_drain() {
    use std::sync::Arc;
    let (client, mut engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let client = Arc::new(client);
    let submission = Arc::new(tokio::sync::Mutex::new(()));
    let mut first = request("lost-ack-dp0", Some(1));
    first.data_parallel_rank = Some(0);
    let pending = {
        let _send = submission.lock().await;
        tokio::time::timeout(Duration::from_secs(5), client.begin_try_generate(first))
            .await
            .unwrap()
            .unwrap()
    };
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::TryAdd(_)
    ));
    let first_ack = tokio::spawn(pending.accepted());

    let mut second = request("accepted-dp1", Some(1));
    second.data_parallel_rank = Some(1);
    let pending = {
        let _send = submission.lock().await;
        tokio::time::timeout(Duration::from_secs(5), client.begin_try_generate(second))
            .await
            .unwrap()
            .unwrap()
    };
    assert!(matches!(
        engines[1].next_received().await,
        EngineRequest::TryAdd(_)
    ));
    engines[1].admission_reply("accepted-dp1", "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = pending.accepted().await.unwrap() else {
        panic!("accepted")
    };
    engines[1].token("accepted-dp1", Some("length"));
    assert_eq!(collect(stream).await.len(), 1);

    let draining = client.clone();
    let drain = tokio::spawn(async move {
        let _send = submission.lock().await;
        draining.drain().await
    });
    for engine in &mut engines {
        assert!(matches!(engine.next_received().await,
            EngineRequest::Control(request) if matches!(*request, ControlRequest::Drain(_))));
        engine.control_reply(ControlOutput::Drain(ts_wire::control::DrainReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
            message: String::new(),
        }));
    }
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), drain)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .len(),
        2
    );
    assert!(!first_ack.is_finished());
    first_ack.abort();
    assert!(matches!(first_ack.await, Err(error) if error.is_cancelled()));
    assert!(
        matches!(engines[0].next_received().await, EngineRequest::Abort(rids) if rids == ["lost-ack-dp0"])
    );
    assert_eq!(client.in_flight(), vec![0, 0]);
}

#[tokio::test]
async fn dropping_sent_admission_before_awaiting_ack_cancels_its_ready_attempt() {
    let (client, mut engine) = ready_client("pending-owner-drop").await;
    let mut input = request("sent-then-dropped", Some(1));
    input.ready_generation = Some(73);
    input.bootstrap_room = Some(91);
    let pending = client.begin_try_generate(input).await.unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::TryAdd(_)
    ));
    assert_eq!(client.in_flight(), vec![1]);
    drop(pending);
    assert!(matches!(engine.next_received().await,
        EngineRequest::ReadyCancel(cancel) if cancel.rid == "sent-then-dropped" && cancel.request_generation == 73));
    assert_eq!(client.in_flight(), vec![0]);
}

#[tokio::test]
async fn terminal_before_atomic_ack_does_not_allow_reusing_the_pending_rid() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let pending = client
        .begin_try_generate(request("pending-terminal", Some(1)))
        .await
        .unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::TryAdd(_)
    ));
    engines[0].token("pending-terminal", Some("length"));
    tokio::time::timeout(Duration::from_secs(5), async {
        while client.in_flight() != [0] {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let duplicate = client
        .begin_try_generate(request("pending-terminal", Some(1)))
        .await;
    assert!(matches!(duplicate, Err(Error::DuplicateRequestId(rid)) if rid == "pending-terminal"));
    engines[0].admission_reply("pending-terminal", "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = pending.accepted().await.unwrap() else {
        panic!("accepted")
    };
    assert_eq!(collect(stream).await.len(), 1);
    let retry = client
        .begin_try_generate(request("pending-terminal", Some(1)))
        .await
        .unwrap();
    assert!(matches!(
        engines[0].next_received().await,
        EngineRequest::TryAdd(_)
    ));
    engines[0].admission_reply("pending-terminal", "busy");
    assert!(matches!(
        retry.accepted().await.unwrap(),
        ts_client::AdmissionResult::Busy
    ));
}

async fn delayed_admission_reply_cannot_own_reused_rid(status: &str) {
    let (client, mut engine) = ready_client("reused-admission").await;
    let old = client
        .begin_try_generate(ready_request("reused-admission-rid", 73))
        .await
        .unwrap();
    let EngineRequest::TryAdd(old_attempt) = engine.next_received().await else {
        panic!("old atomic request");
    };
    drop(old);
    assert_eq!(
        engine.next_received().await,
        cancel("reused-admission-rid", 73, None)
    );
    let current = client
        .begin_try_generate(ready_request("reused-admission-rid", 74))
        .await
        .unwrap();
    let EngineRequest::TryAdd(new_attempt) = engine.next_received().await else {
        panic!("new atomic request");
    };
    assert_ne!(old_attempt.attempt_nonce, new_attempt.attempt_nonce);
    let completion = current.accepted();
    tokio::pin!(completion);

    // The explicit control reply shares the output socket with the old ACK,
    // so its arrival proves the client has processed that ACK without a sleep.
    let barrier = client.drain();
    tokio::pin!(barrier);
    tokio::select! {
        result = &mut barrier => panic!("unacknowledged barrier returned: {result:?}"),
        received = engine.received.recv() => assert!(matches!(received,
            Some(EngineRequest::Control(request)) if matches!(*request, ControlRequest::Drain(_)))),
    }
    engine.admission_reply_with_nonce("reused-admission-rid", &old_attempt.attempt_nonce, status);
    engine.control_reply(ControlOutput::Drain(ts_wire::control::DrainReqOutput {
        rid: None,
        http_worker_ipc: None,
        success: true,
        message: String::new(),
    }));
    assert_eq!(barrier.await.unwrap().len(), 1);
    tokio::select! {
        biased;
        result = &mut completion => panic!("old {status} completed a new admission: {}", result.is_ok()),
        () = std::future::ready(()) => {},
    }
    assert_eq!(client.in_flight(), [1]);
    engine.admission_reply("reused-admission-rid", "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = completion.await.unwrap() else {
        panic!("only the new native ACK may accept the new request")
    };
    drop(stream);
    assert_eq!(
        engine.next_received().await,
        cancel("reused-admission-rid", 74, None)
    );
    assert_eq!(client.in_flight(), [0]);
}

#[tokio::test]
async fn delayed_busy_cannot_own_reused_admission() {
    delayed_admission_reply_cannot_own_reused_rid("busy").await;
}

#[tokio::test]
async fn delayed_accepted_cannot_own_reused_admission() {
    delayed_admission_reply_cannot_own_reused_rid("accepted").await;
}

#[tokio::test]
async fn delayed_rejected_cannot_own_reused_admission() {
    delayed_admission_reply_cannot_own_reused_rid("rejected").await;
}

#[tokio::test]
async fn admission_reply_must_match_both_selected_engine_and_attempt_nonce() {
    let handshake = ipc_address("admission-producer-match");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &handshake,
        2,
        Routing::BootstrapRoom,
    )));
    let mut engines = vec![
        common::start_as(&handshake, 0, 0, 2, Role::Ready("nonce-dp0")),
        common::start_as(&handshake, 1, 1, 2, Role::Ready("nonce-dp1")),
    ];
    let client = connecting.await.unwrap().unwrap();
    let mut request = ready_request("nonce-route", 97);
    request.data_parallel_rank = Some(0);
    let pending = client.begin_try_generate(request).await.unwrap();
    let EngineRequest::TryAdd(attempt) = engines[0].next_received().await else {
        panic!("atomic request")
    };
    let completion = pending.accepted();
    tokio::pin!(completion);
    let barrier = client.drain();
    tokio::pin!(barrier);
    for engine in &mut engines {
        tokio::select! {
            result = &mut barrier => panic!("unacknowledged barrier returned: {result:?}"),
            received = engine.received.recv() => assert!(matches!(received,
                Some(EngineRequest::Control(request)) if matches!(*request, ControlRequest::Drain(_)))),
        }
    }
    engines[0].admission_reply_with_nonce("nonce-route", "a-different-attempt", "accepted");
    engines[1].admission_reply_with_nonce("nonce-route", &attempt.attempt_nonce, "busy");
    for engine in &engines {
        engine.control_reply(ControlOutput::Drain(ts_wire::control::DrainReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
            message: String::new(),
        }));
    }
    assert_eq!(barrier.await.unwrap().len(), 2);
    tokio::select! {
        biased;
        result = &mut completion => panic!("foreign ACK completed admission: {}", result.is_ok()),
        () = std::future::ready(()) => {},
    }
    assert_eq!(client.in_flight(), [1, 0]);
    engines[0].admission_reply_with_nonce("nonce-route", &attempt.attempt_nonce, "accepted");
    let ts_client::AdmissionResult::Accepted(stream) = completion.await.unwrap() else {
        panic!("accepted")
    };
    drop(stream);
    assert_eq!(
        engines[0].next_received().await,
        cancel("nonce-route", 97, None)
    );
    assert_eq!(client.in_flight(), [0, 0]);
}

#[tokio::test]
async fn atomic_retirement_keeps_its_ticket_after_cancel_and_busy_is_an_error_not_a_receipt() {
    let address = ipc_address("retirement-atomic");
    let client = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::BootstrapRoom,
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::RetirementReady("retiring-native"));
    let client = client.await.unwrap().unwrap();
    client.enable_request_retirement(2).unwrap();
    let mut input = ready_request("retiring-atomic", 17);
    input.retirement_nonce = Some("caller-retirement-nonce".into());
    let (pending, ticket) = client
        .begin_try_generate_with_retirement(input)
        .await
        .unwrap();
    let EngineRequest::TryAdd(attempt) = engine.next_received().await else {
        panic!("the same atomic submission path");
    };
    assert_eq!(
        attempt.request.retirement_nonce.as_deref(),
        Some("caller-retirement-nonce")
    );
    assert_ne!(attempt.attempt_nonce, "caller-retirement-nonce");
    engine.admission_installed("retiring-atomic", 23);
    let ts_client::AdmissionResult::Accepted(stream) = pending.accepted().await.unwrap() else {
        panic!("native accepted");
    };
    drop(stream);
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::ReadyCancel(_)
    ));
    assert!(matches!(
        ticket.wait(Duration::ZERO).await,
        Err(Error::RetirementTimeout { .. })
    ));
    let receipt = ts_wire::RequestRetired {
        rid: "retiring-atomic".into(),
        retirement_nonce: "caller-retirement-nonce".into(),
        admission_id: 23,
        observer_id: "retiring-native".into(),
        producer_engine_index: 0,
        replica_ranks: vec![0],
        outcome: "cancelled".into(),
        remaining: Default::default(),
        claim: None,
        observed_at_unix_ms: 123,
        retired_preparations: Vec::new(),
    };
    engine.retired(receipt.clone());
    assert_eq!(ticket.wait(Duration::from_secs(2)).await.unwrap(), receipt);
    assert_eq!(client.next_retired_notice().await.unwrap(), receipt);
    let (pending, refused) = client
        .begin_try_generate_with_retirement(ready_request("busy-retirement", 18))
        .await
        .unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::TryAdd(_)
    ));
    engine.admission_reply("busy-retirement", "busy");
    assert!(matches!(
        pending.accepted().await.unwrap(),
        ts_client::AdmissionResult::Busy
    ));
    assert!(matches!(
        refused.wait(Duration::from_secs(2)).await,
        Err(Error::Unavailable(StreamError::RetirementRefused(_)))
    ));
}

#[tokio::test]
async fn cancelling_before_atomic_acceptance_keeps_late_native_enrollment_bound_to_the_ticket() {
    let address = ipc_address("retirement-early-cancel");
    let client = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::BootstrapRoom,
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::RetirementReady("late-native"));
    let client = client.await.unwrap().unwrap();
    client.enable_request_retirement(2).unwrap();
    let mut input = ready_request("cancel-before-accept", 17);
    input.retirement_nonce = Some("retire-before-accept".into());
    let (pending, ticket) = client
        .begin_try_generate_with_retirement(input)
        .await
        .unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::TryAdd(_)
    ));
    drop(pending);
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::ReadyCancel(_)
    ));
    // The admission waiter is gone, but its original atomic-to-retirement binding
    // must survive so an ACK from this exact cancelled send can still be verified.
    engine.admission_installed("cancel-before-accept", 31);
    let receipt = ts_wire::RequestRetired {
        rid: "cancel-before-accept".into(),
        retirement_nonce: "retire-before-accept".into(),
        admission_id: 31,
        observer_id: "late-native".into(),
        producer_engine_index: 0,
        replica_ranks: vec![0],
        outcome: "cancelled".into(),
        remaining: Default::default(),
        claim: None,
        observed_at_unix_ms: 123,
        retired_preparations: Vec::new(),
    };
    engine.retired(receipt.clone());
    assert_eq!(ticket.wait(Duration::from_secs(2)).await.unwrap(), receipt);
    assert_eq!(client.next_retired_notice().await.unwrap(), receipt);
}

#[tokio::test]
async fn local_hello_first_keeps_native_retirement_and_execution_gates_independent() {
    let address = ipc_address("retirement-local-hello-first");
    let client = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::BootstrapRoom,
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::RetirementReady("local-native"));
    let client = client.await.unwrap().unwrap();
    client.enable_request_retirement(1).unwrap();
    let mut input = ready_request("hello-first-receipt", 17);
    input.retirement_nonce = Some("local-nonce".into());
    let (pending, ticket) = client
        .begin_try_generate_with_retirement(input)
        .await
        .unwrap();
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::TryAdd(_)
    ));
    engine.admission_installed("hello-first-receipt", 23);
    let ts_client::AdmissionResult::Accepted(stream) = pending.accepted().await.unwrap() else {
        panic!("positive native local admission");
    };
    let mut claim = ready_claim("hello-first-receipt", "local-native", "local-native");
    claim.residency_id = claim.reservation_id;
    let mut hello = ts_wire::ReadyNotice {
        kind: "ExecutorHello".into(),
        claim: claim.clone(),
        reply_route: "test-route".into(),
        prefix_end_seq: 1,
        migration: None,
        producer_engine_index: Some(0),
        retirement_nonce: Some("local-nonce".into()),
    };
    for _ in 0..2 {
        engine.ready_notice(hello.clone());
        notice(&client, "ExecutorHello", &claim).await;
    }
    let executor = client
        .observe_executor_retirement(0, &claim, "local-nonce")
        .unwrap();
    assert!(matches!(
        executor.wait(Duration::ZERO).await,
        Err(Error::RetirementTimeout { .. })
    ));
    assert!(matches!(
        client.accept_executor(0, claim.clone()).await,
        Err(Error::InvalidRequest(_))
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(30), engine.next_received())
            .await
            .is_err()
    );
    hello.kind = "ClaimConfirmed".into();
    engine.ready_notice(hello.clone());
    notice(&client, "ClaimConfirmed", &claim).await;
    assert!(client
        .accept_executor(0, claim.clone())
        .await
        .unwrap()
        .is_none());
    assert_eq!(
        engine.next_received().await,
        EngineRequest::ExecutorAccepted(Box::new(claim.clone()))
    );
    engine.ready_token(&claim, 2, Some("length"));
    assert_eq!(tokens(&collect(stream).await), [2]);
    let proof = ts_wire::RequestRetired {
        rid: claim.rid.clone(),
        retirement_nonce: "local-nonce".into(),
        admission_id: 23,
        observer_id: "local-native".into(),
        producer_engine_index: 0,
        replica_ranks: vec![0],
        outcome: "completed".into(),
        remaining: Default::default(),
        claim: Some(claim),
        observed_at_unix_ms: 123,
        retired_preparations: Vec::new(),
    };
    engine.retired(proof.clone());
    assert_eq!(ticket.wait(Duration::from_secs(2)).await.unwrap(), proof);
    assert_eq!(executor.wait(Duration::from_secs(2)).await.unwrap(), proof);
    assert_eq!(client.next_retired_notice().await.unwrap(), proof);
    engine.ready_notice(hello);
    assert!(
        tokio::time::timeout(Duration::from_millis(30), client.next_ready_notice())
            .await
            .is_err()
    );
    assert!(client.closed().is_none());
    let (_pending, _ticket) = client
        .begin_try_generate_with_retirement(ready_request("hello-first-receipt", 18))
        .await
        .unwrap();
}

#[tokio::test]
async fn a_late_hello_after_consumed_native_retirement_cannot_reopen_the_ticket_on_the_wire() {
    let address = ipc_address("retirement-late-hello");
    let client = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::BootstrapRoom,
    )));
    let engine = common::start_as(&address, 0, 0, 1, Role::RetirementReady("target-native"));
    let client = client.await.unwrap().unwrap();
    client.enable_request_retirement(1).unwrap();
    let claim = ready_claim("imported", "source-native", "target-native");
    let mut notice = ts_wire::ReadyNotice {
        kind: "RetirementEnrolled".into(),
        claim: claim.clone(),
        reply_route: "test-route".into(),
        prefix_end_seq: 1,
        migration: None,
        producer_engine_index: None,
        retirement_nonce: Some("import-nonce".into()),
    };
    engine.ready_notice(notice.clone());
    assert_eq!(
        client.next_ready_notice().await.unwrap().kind,
        "RetirementEnrolled"
    );
    let ticket = client
        .observe_executor_retirement(0, &claim, "import-nonce")
        .unwrap();
    let proof = ts_wire::RequestRetired {
        rid: "imported".into(),
        retirement_nonce: "import-nonce".into(),
        admission_id: claim.reservation_id,
        observer_id: "target-native".into(),
        producer_engine_index: 0,
        replica_ranks: vec![0],
        outcome: "cancelled".into(),
        remaining: Default::default(),
        claim: Some(claim),
        observed_at_unix_ms: 123,
        retired_preparations: Vec::new(),
    };
    engine.retired(proof.clone());
    assert_eq!(ticket.wait(Duration::from_secs(2)).await.unwrap(), proof);
    assert_eq!(client.next_retired_notice().await.unwrap(), proof);
    notice.kind = "ExecutorHello".into();
    engine.ready_notice(notice);
    assert!(
        tokio::time::timeout(Duration::from_millis(30), client.next_ready_notice())
            .await
            .is_err(),
        "an old hello cannot be forwarded as a new executor enrollment"
    );
    let (_pending, _ticket) = client
        .begin_try_generate_with_retirement(ready_request("fresh-after-late-hello", 18))
        .await
        .expect("the consumed old ticket cannot occupy the only tracking slot again");
}

#[test]
fn consuming_output_rows_preserves_request_timing_and_legacy_missing_values() {
    use ts_wire::BatchTokenIDOutSlim;
    let hex = include_str!("../../ts-wire/tests/fixtures/output_slim_timing.hex");
    let frames = hex
        .lines()
        .map(|line| {
            bytes::Bytes::from(
                (0..line.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&line[i..i + 2], 16).unwrap())
                    .collect::<Vec<u8>>(),
            )
        })
        .collect::<Vec<_>>();
    let mut batch: BatchTokenIDOutSlim = ts_wire::decode_frames(&frames).unwrap();
    let timing = batch.request_timing[0].take().unwrap();
    batch.request_timing.clear();
    let legacy = OutputChunk::from_batch(batch.clone())
        .unwrap()
        .collect::<Vec<_>>();
    assert!(legacy
        .iter()
        .all(|(_, chunk)| chunk.request_timing.is_none()));
    batch.request_timing = vec![None, Some(timing.clone())];
    let borrowed = batch
        .requests()
        .unwrap()
        .map(|row| (row.rid.to_owned(), OutputChunk::from(&row)))
        .collect::<Vec<_>>();
    let consumed = OutputChunk::from_batch(batch).unwrap().collect::<Vec<_>>();
    assert_eq!(consumed, borrowed);
    assert_eq!(consumed[1].1.request_timing, Some(timing));
    assert_eq!(consumed[0].1.request_timing, None);
}

#[tokio::test]
async fn wait_closed_reports_an_engine_shutdown() {
    let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    assert_eq!(client.closed(), None);
    // Subscribe both waiters before the close so the notification path, not
    // just the stored-value path, is exercised. The timeout turns a lost
    // wakeup into a failure instead of a hung test.
    let client = std::sync::Arc::new(client);
    let first = {
        let client = client.clone();
        tokio::spawn(async move { client.wait_closed().await })
    };
    let second = {
        let client = client.clone();
        tokio::spawn(async move { client.wait_closed().await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    engines[0].shut_down();
    let (first, second) = tokio::time::timeout(Duration::from_secs(5), async {
        (first.await.unwrap(), second.await.unwrap())
    })
    .await
    .expect("the close reaches every waiter");
    assert_eq!(first, StreamError::EngineDead);
    assert_eq!(second, StreamError::EngineDead);
    assert_eq!(client.closed(), Some(StreamError::EngineDead));
}

#[tokio::test]
async fn wait_closed_remembers_a_close_that_preceded_the_waiter() {
    let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    engines[0].shut_down();
    // Probe until the closure is visible, so it is guaranteed to predate the
    // first `wait_closed` subscription. Subscribing afterwards must still see
    // the remembered reason instead of waiting forever.
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut probe = 0;
        loop {
            let rid = format!("probe-{probe}");
            probe += 1;
            if matches!(
                client.generate(request(&rid, Some(1))).await,
                Err(Error::Unavailable(StreamError::EngineDead))
            ) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the engine shutdown closes the client");
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), client.wait_closed())
            .await
            .expect("a close before the waiter is remembered"),
        StreamError::EngineDead
    );
}

#[tokio::test]
async fn a_waiter_outlives_the_client_and_sees_its_drop() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    // The future owns its subscription instead of borrowing the client, so a
    // supervisor can drop its last handle while waiting and still learn why.
    let closed = client.wait_closed();
    drop(client);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), closed)
            .await
            .expect("the drop resolves the waiter"),
        StreamError::ClientClosed
    );
}

#[tokio::test]
async fn stale_engines_reports_a_rank_that_vanished_without_announcing_it() {
    let (client, mut engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    // The handshake is each engine's last sign of life, so a just-started
    // worker is not stale even though it has not reported load yet.
    assert!(client.stale_engines(Duration::from_secs(30)).is_empty());
    // A request per rank, so each one reports load.
    for rank in 0..2 {
        let pinned = TokenizedGenerateReqInput {
            data_parallel_rank: Some(rank),
            ..request(&format!("report-{rank}"), Some(1))
        };
        collect(client.generate(pinned).await.unwrap()).await;
    }
    assert!(client.stale_engines(Duration::from_secs(30)).is_empty());
    assert_eq!(client.fresh_loads(Duration::from_secs(30)).len(), 2);
    // Engine 0 disappears without the Dead sentinel. The client sees no peer
    // loss and does not close, so only the silence identifies it.
    drop(engines.remove(0));
    // Well past the age bound below, so the vanished rank is stale on age
    // alone. Keep the survivor reporting so its own freshness does not
    // depend on how the test thread is scheduled.
    tokio::time::sleep(Duration::from_millis(650)).await;
    let bound = Duration::from_millis(600);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            engines[0].report_load().await;
            if client.stale_engines(bound) == vec![0] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the survivor's reports reach the client");
    assert_eq!(client.closed(), None);
    // The all-or-nothing load set cannot say which rank went quiet.
    assert!(client.fresh_loads(bound).is_empty());
}

/// The only engine disappears without the Dead sentinel: nothing closes the
/// client (the PULL queue simply waits with no peer), and the rank turns
/// stale once its grace passes.
#[tokio::test]
async fn a_silently_killed_only_engine_stays_silent_and_turns_stale() {
    let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    drop(engines);
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(client.closed(), None);
    assert_eq!(client.stale_engines(Duration::from_millis(600)), vec![0]);
}

/// The whole group goes quiet without announcing it: the client stays open
/// and names every engine. A caller reads this as a blocked group, not as
/// every rank dying at once (see `EngineClient::stale_engines`).
#[tokio::test]
async fn a_quiet_group_names_every_engine() {
    let (client, engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    drop(engines);
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(client.closed(), None);
    assert_eq!(client.stale_engines(Duration::from_millis(600)), vec![0, 1]);
}

#[tokio::test]
async fn stale_engines_names_engines_by_wire_index() {
    // Engine indices start at `first_engine_index`, so they differ from both
    // the attention-DP rank and the client's slot.
    let handshake_address = ipc_address("offset-handshake");
    let mut configured = config(
        &handshake_address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    );
    configured.first_engine_index = 7;
    let client = tokio::spawn(EngineClient::connect(configured));
    let engines: Vec<FakeEngine> = (0..2)
        .map(|offset| start(&handshake_address, 7 + offset, i64::from(offset), 2))
        .collect();
    let client = client.await.unwrap().unwrap();
    let bound = Duration::from_millis(600);
    // The handshake is each engine's last sign of life, so neither is stale
    // before the bound has passed without a report. A generous bound keeps
    // this assertion true even if the test thread is descheduled here.
    assert!(client.stale_engines(Duration::from_secs(30)).is_empty());
    // Past the bound with no report, both are named by wire index (7 and 8),
    // not by attention-DP rank (0 and 1) or by client slot.
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(client.stale_engines(bound), vec![7, 8]);
    // Pinning by attention-DP rank 0 reaches wire index 7: its identity is
    // built from the index, and the reply's token names the engine that
    // served it (1000 * index + step).
    let pinned = TokenizedGenerateReqInput {
        data_parallel_rank: Some(0),
        ..request("offset-report", Some(1))
    };
    let chunks = collect(client.generate(pinned).await.unwrap()).await;
    assert_eq!(tokens(&chunks), [7001]);
    // Engine 7 keeps reporting, so only the quiet index 8 stays named.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            engines[0].report_load().await;
            if client.stale_engines(bound) == vec![8] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("engine 7's reports reach the client");
}

#[tokio::test]
async fn an_idle_engine_that_keeps_reporting_stays_fresh() {
    let (client, engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let bound = Duration::from_millis(300);
    // The handshake keeps it fresh until the bound passes without a report.
    // A generous bound keeps this assertion true even if the test thread is
    // descheduled here.
    assert!(client.stale_engines(Duration::from_secs(30)).is_empty());
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(client.stale_engines(bound), vec![0]);
    // The heartbeat, not a request, is what keeps an idle engine fresh. The
    // report reaches the client asynchronously, so keep sending and wait for
    // the effect rather than for the send.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            engines[0].report_load().await;
            if client.stale_engines(bound).is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the heartbeat reaches the client");
}

#[tokio::test]
async fn stale_engines_leaves_out_an_encode_server() {
    // An encode server takes encode requests only and never publishes load,
    // so its report's age says nothing about it.
    let handshake_address = ipc_address("encoder-handshake");
    let client = tokio::spawn(EngineClient::connect(config(
        &handshake_address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let _engine = common::start_as(&handshake_address, 0, 0, 1, Role::Encoder);
    let client = client.await.unwrap().unwrap();
    // Every engine is past a zero bound, so only the load-report filter can
    // leave the encode server out.
    assert_eq!(client.stale_engines(Duration::ZERO), Vec::<u16>::new());
}

#[tokio::test]
async fn cancelled_control_does_not_steal_a_late_reply() {
    let address = ipc_address("cancel-control");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::GatedScheduler);
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let flush = || {
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })
    };
    let first_client = client.clone();
    let first = tokio::spawn(async move { first_client.control(flush()).await });
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let second_client = client.clone();
    let mut second = tokio::spawn(async move { second_client.control(flush()).await });
    // Give the next caller a chance to reach the serialized operation.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut second)
            .await
            .is_err()
    );
    engine.control_replies.add_permits(1);
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    // The first operation's late acknowledgement must not complete the second.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut second)
            .await
            .is_err()
    );
    engine.control_replies.add_permits(1);
    let outputs = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert!(matches!(&outputs[0], ControlOutput::FlushCache(reply) if reply.success));
}

#[tokio::test]
async fn cancelled_control_waits_for_every_engine_reply() {
    let address = ipc_address("cancel-control-all-engines");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut engines = (0..2)
        .map(|index| common::start_as(&address, index, i64::from(index), 2, Role::GatedScheduler))
        .collect::<Vec<_>>();
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let flush = || {
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })
    };
    let first_client = client.clone();
    let first = tokio::spawn(async move { first_client.control(flush()).await });
    for engine in &mut engines {
        assert!(matches!(
            engine.next_received().await,
            EngineRequest::Control(_)
        ));
    }
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    let second_client = client.clone();
    let mut second = tokio::spawn(async move { second_client.control(flush()).await });
    engines[0].control_replies.add_permits(1);
    // One rank's reply is insufficient to release the first operation's turn.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), engines[0].received.recv())
            .await
            .is_err()
    );
    engines[1].control_replies.add_permits(1);
    for engine in &mut engines {
        assert!(matches!(
            engine.next_received().await,
            EngineRequest::Control(_)
        ));
    }
    engines[0].control_replies.add_permits(1);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut second)
            .await
            .is_err()
    );
    engines[1].control_replies.add_permits(1);
    let replies = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(replies.len(), 2);
}

#[tokio::test]
async fn control_ownership_survives_the_callers_runtime() {
    let address = ipc_address("control-caller-runtime");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::GatedScheduler);
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let flush = || {
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })
    };
    let first_client = client.clone();
    let (shutdown, stopping) = tokio::sync::oneshot::channel();
    let caller = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            tokio::spawn(async move { first_client.control(flush()).await });
            stopping.await.unwrap();
        });
        // Dropping this runtime cancels its tasks, including the caller.
    });
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    shutdown.send(()).unwrap();
    tokio::task::spawn_blocking(move || caller.join().unwrap())
        .await
        .unwrap();

    let second_client = client.clone();
    let mut second = tokio::spawn(async move { second_client.control(flush()).await });
    // The first operation still owns the turn after the caller's runtime exits.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), engine.received.recv())
            .await
            .is_err()
    );
    engine.control_replies.add_permits(1);
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut second)
            .await
            .is_err()
    );
    engine.control_replies.add_permits(1);
    let replies = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(replies.len(), 1);
    assert!(matches!(&replies[0], ControlOutput::FlushCache(reply) if reply.success));
}

#[tokio::test]
async fn dropped_client_prevents_a_cancelled_control_task_from_sending() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut operation = Box::pin(
        client.control(ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })),
    );
    // This current-thread runtime cannot run the spawned task between this
    // single poll and dropping the client.
    assert!(poll_fn(|cx| Poll::Ready(operation.as_mut().poll(cx)))
        .await
        .is_pending());
    drop(operation);
    drop(client);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), engines[0].received.recv())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn partial_control_send_failure_closes_the_connection() {
    let address = ipc_address("partial-control-send");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut first = common::start_as(&address, 0, 0, 2, Role::GatedScheduler);
    let second = start(&address, 1, 1, 2);
    let client = connecting.await.unwrap().unwrap();
    let mut stream = client
        .generate(TokenizedGenerateReqInput {
            data_parallel_rank: Some(0),
            ..request("live", None)
        })
        .await
        .unwrap();
    next(&mut stream).await.unwrap().unwrap();
    assert!(matches!(first.next_received().await, EngineRequest::Add(_)));
    second.disconnect_input().await;
    // Observe the real ZMQ disconnect before broadcasting to the two engines.
    tokio::time::timeout(Duration::from_secs(5), async {
        for i in 0.. {
            let probe = TokenizedGenerateReqInput {
                data_parallel_rank: Some(1),
                ..request(&format!("probe-{i}"), None)
            };
            if client.generate(probe).await.is_err() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let flush = || {
        ControlRequest::FlushCache(FlushCacheReqInput {
            rid: None,
            http_worker_ipc: None,
        })
    };
    assert!(matches!(
        client.control(flush()).await,
        Err(Error::Zmq(_)) | Err(Error::SendTimeout { .. })
    ));
    assert!(matches!(
        first.next_received().await,
        EngineRequest::Control(_)
    ));
    first.control_replies.add_permits(1);
    assert!(matches!(
        client.control(flush()).await,
        Err(Error::Unavailable(_))
    ));
    assert!(matches!(
        next(&mut stream).await,
        Some(Err(StreamError::Transport(_)))
    ));
    assert_eq!(next(&mut stream).await, None);
    assert_eq!(client.in_flight(), [0, 0]);
}

fn flush_request() -> ControlRequest {
    ControlRequest::FlushCache(FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    })
}

#[tokio::test]
async fn owned_control_deadline_survives_caller_cancellation() {
    let address = ipc_address("owned-deadline");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut engines: Vec<_> = (0..2)
        .map(|index| common::start_as(&address, index, i64::from(index), 2, Role::GatedScheduler))
        .collect();
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let mut stream = client.generate(request("waiting", None)).await.unwrap();
    next(&mut stream).await.unwrap().unwrap();
    // Drain the add request from whichever rank received it.
    for engine in &mut engines {
        let _ = engine.received.try_recv();
    }
    let owner = client.clone();
    let operation = tokio::spawn(async move {
        owner
            .control_with_timeout(flush_request(), Duration::from_secs(2))
            .await
    });
    for engine in &mut engines {
        assert!(matches!(
            engine.next_received().await,
            EngineRequest::Control(_)
        ));
    }
    engines[0].control_replies.add_permits(1);
    operation.abort();
    assert!(operation.await.unwrap_err().is_cancelled());
    let queued = client.control(flush_request());
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), queued)
            .await
            .unwrap(),
        Err(Error::Unavailable(StreamError::ControlTimeout { .. }))
    ));
    assert!(matches!(
        next(&mut stream).await,
        Some(Err(StreamError::ControlTimeout { .. }))
    ));
    assert_eq!(next(&mut stream).await, None);
    assert_eq!(client.in_flight(), [0, 0]);
    engines[1].control_replies.add_permits(1);
    // A late acknowledgement cannot reopen the connection or complete a new call.
    assert!(matches!(
        client.control(flush_request()).await,
        Err(Error::Unavailable(StreamError::ControlTimeout { .. }))
    ));
}

#[tokio::test]
async fn control_queue_timeout_does_not_close_or_dispatch() {
    let address = ipc_address("queue-deadline");
    let connecting = tokio::spawn(EngineClient::connect(config(
        &address,
        1,
        Routing::Aggregated(LoadBalance::RoundRobin),
    )));
    let mut engine = common::start_as(&address, 0, 0, 1, Role::GatedScheduler);
    let client = std::sync::Arc::new(connecting.await.unwrap().unwrap());
    let owner = client.clone();
    let first = tokio::spawn(async move { owner.control(flush_request()).await });
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    assert!(matches!(
        client
            .control_with_timeout(flush_request(), Duration::from_millis(50))
            .await,
        Err(Error::ControlQueueTimeout { .. })
    ));
    engine.control_replies.add_permits(1);
    assert_eq!(first.await.unwrap().unwrap().len(), 1);
    assert!(engine.received.try_recv().is_err());
    let owner = client.clone();
    let third = tokio::spawn(async move {
        owner
            .control_with_timeout(flush_request(), Duration::from_secs(5))
            .await
    });
    assert!(matches!(
        engine.next_received().await,
        EngineRequest::Control(_)
    ));
    engine.control_replies.add_permits(1);
    assert_eq!(third.await.unwrap().unwrap().len(), 1);
}

#[tokio::test]
async fn invalid_control_deadlines_leave_the_connection_usable() {
    let (client, mut engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    for budget in [Duration::ZERO, Duration::MAX] {
        assert!(matches!(
            client.control_with_timeout(flush_request(), budget).await,
            Err(Error::InvalidRequest(_))
        ));
    }
    assert!(engines[0].received.try_recv().is_err());
    assert_eq!(
        client
            .control_with_timeout(flush_request(), Duration::from_secs(5))
            .await
            .unwrap()
            .len(),
        1
    );
}
