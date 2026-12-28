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
use omq_tokio::{Options, Socket, SocketType};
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

/// Fill the send path to engine `rank`, whose input is paused, so the next
/// send to it waits until the engine reads again. The socket queues sends
/// and the engine's socket reads ahead, so the path is full once a send
/// makes no progress for a while. Each filler request is aborted at once:
/// none stays in flight, and a silent scheduler answers neither.
async fn fill_send_queue(client: &EngineClient, rank: i64) {
    for i in 0.. {
        let rid = format!("filler-{i}");
        let filler = TokenizedGenerateReqInput {
            data_parallel_rank: Some(rank),
            ..request(&rid, None)
        };
        // A filler cut off here is dropped, and its stream aborts it later.
        let sent = tokio::time::timeout(Duration::from_millis(200), async {
            let _stream = client.generate(filler).await.unwrap();
            assert!(client.abort(&rid).await.unwrap());
        });
        if sent.await.is_err() {
            return;
        }
    }
}

#[tokio::test]
async fn measured_add_counts_the_actual_frames_and_skips_unsubmitted_requests() {
    let (client, mut engines) = connect_silent(1).await;
    let mut req = request("measured", None);
    req.input_ids = Some(vec![10; 4096]);
    let expected = EngineRequest::Add(Box::new(req.clone())).to_frames();
    let mut observed = None;
    let stream = client
        .generate_observed(req.clone(), |stats| observed = Some(stats))
        .await
        .unwrap();
    let stats = observed.unwrap();
    assert_eq!(stats.outcome, ts_client::AddOutcome::Sent);
    assert_eq!(stats.bytes, expected.iter().map(|b| b.len()).sum::<usize>());
    assert!(matches!(engines[0].next_received().await, EngineRequest::Add(sent) if *sent == req));
    let duplicate = client
        .generate_observed(req, |_| panic!("duplicate did not send"))
        .await;
    assert!(matches!(duplicate, Err(Error::DuplicateRequestId(_))));
    drop(stream);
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
    fill_send_queue(&client, 0).await;
    let mut blocker = Box::pin(client.generate(request("blocker", None)));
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
        fill_send_queue(&client, 0).await;
        let mut blocker = Box::pin(client.generate(request("blocker", None)));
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

    // Fill the actual socket's send path to the engine. No fake send
    // result determines the race.
    fill_send_queue(&client, 0).await;
    let interrupted = TokenizedGenerateReqInput {
        data_parallel_rank: Some(0),
        ..request("interrupted", None)
    };
    let mut observed = None;
    let mut submission =
        Box::pin(client.generate_observed(interrupted, |stats| observed = Some(stats)));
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
    assert_eq!(observed.unwrap().outcome, ts_client::AddOutcome::Cancelled);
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
        fill_send_queue(&client, 0).await;
        let mut blocker = Box::pin(client.generate(TokenizedGenerateReqInput {
            data_parallel_rank: Some(0),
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
    // The old request's output precedes the flush's on the engine's one
    // output connection, so it cannot reach the replacement.
    collect(client.generate(request("flush", Some(1))).await.unwrap()).await;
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
            let mut stats = None;
            if client
                .generate_observed(probe, |sample| stats = Some(sample))
                .await
                .is_err()
            {
                assert_eq!(stats.unwrap().outcome, ts_client::AddOutcome::Failed);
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
async fn a_killed_engine_ends_every_stream() {
    let (client, mut engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    let mut a = client.generate(request("a", None)).await.unwrap();
    let mut b = client.generate(request("b", None)).await.unwrap();
    next(&mut a).await.unwrap().unwrap();
    next(&mut b).await.unwrap().unwrap();

    // Gone without the shutdown notice, as when the process is killed.
    drop(engines.remove(0));
    assert!(matches!(
        next(&mut a).await,
        Some(Err(StreamError::Transport(_)))
    ));
    assert!(matches!(
        next(&mut b).await,
        Some(Err(StreamError::Transport(_)))
    ));
    assert!(matches!(
        client.generate(request("c", Some(1))).await,
        Err(Error::Unavailable(StreamError::Transport(_)))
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

/// The client learns that an engine is gone from its output connection, so
/// it accepts no engine without one.
#[tokio::test]
async fn an_engine_without_an_output_connection_is_not_accepted() {
    let handshake_address = ipc_address("handshake");
    let mut config = config(
        &handshake_address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    );
    config.handshake_timeout = Duration::from_millis(500);
    let client = tokio::spawn(EngineClient::connect(config));
    let _complete = start(&handshake_address, 0, 0, 2);
    let _outputless = common::start_as(&handshake_address, 1, 1, 2, Role::OutputlessScheduler);
    match client.await.unwrap() {
        Err(Error::HandshakeTimeout {
            stage,
            pending,
            timeout,
        }) => {
            assert_eq!((stage, pending), ("output connection", vec![]));
            assert_eq!(timeout, Duration::from_millis(500));
        }
        other => panic!("expected a handshake timeout, got {:?}", other.err()),
    }
}

/// The remaining engines may take up to the handshake timeout to start.
#[tokio::test]
async fn an_engine_that_leaves_while_others_start_fails_the_handshake_at_once() {
    let handshake_address = ipc_address("handshake");
    let mut config = config(
        &handshake_address,
        2,
        Routing::Aggregated(LoadBalance::RoundRobin),
    );
    config.handshake_timeout = Duration::from_secs(600);
    config.output_address = ipc_address("output");
    let output_address = config.output_address.clone();
    let client = tokio::spawn(EngineClient::connect(config));
    let output = Socket::new(SocketType::Push, Options::default());
    output.connect(output_address.as_str()).await.unwrap();
    output
        .wait_connected(1, Duration::from_secs(30))
        .await
        .unwrap();
    // Until the client has seen the connection too.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!client.is_finished());
    output.close().await.unwrap();
    let refused = tokio::time::timeout(Duration::from_secs(30), client).await;
    match refused.expect("the client noticed").unwrap() {
        Err(Error::Handshake(reason)) => assert!(reason.contains("output"), "{reason}"),
        other => panic!("expected a refused handshake, got {:?}", other.err()),
    }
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
async fn stale_engines_reports_a_rank_that_went_silent_without_announcing_it() {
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
    // Engine 0 hangs: it stays connected but sends nothing, not even the
    // Dead sentinel. The client does not close, so only the silence
    // identifies it.
    let _hung = engines.remove(0);
    // Well past the age bound below, so the silent rank is stale on age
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

/// The only engine hangs without the Dead sentinel and keeps its
/// connection: nothing closes the client, and the rank turns stale once
/// its grace passes.
#[tokio::test]
async fn a_hung_only_engine_stays_silent_and_turns_stale() {
    let (client, _engines) = connect(1, Routing::Aggregated(LoadBalance::RoundRobin)).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(client.closed(), None);
    assert_eq!(client.stale_engines(Duration::from_millis(600)), vec![0]);
}

/// The whole group goes quiet, still connected, without announcing it: the
/// client stays open and names every engine. A caller reads this as a
/// blocked group, not as every rank dying at once (see
/// `EngineClient::stale_engines`).
#[tokio::test]
async fn a_quiet_group_names_every_engine() {
    let (client, _engines) = connect(2, Routing::Aggregated(LoadBalance::RoundRobin)).await;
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
