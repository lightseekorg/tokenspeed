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

//! The engine's side of the wire against the frontend client, over real
//! sockets: what a scheduler and an EPD encode server register as, and the
//! encode server's intake.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use ts_client::{ClientConfig, ClientListener, EngineClient, LoadBalance, Routing};
use ts_control::{
    encode::Intake,
    event_loop::Frontend,
    transport::{EncodeIntake, EngineTransport, TransportError},
};
use ts_wire::{
    frames::{REQUEST_CONTROL, REQUEST_ENCODE},
    EncodeRequest, EngineCoreReadyResponse,
};

fn ipc(name: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "ts-control-wire-{}-{name}-{n}.sock",
        std::process::id()
    ));
    format!("ipc://{}", path.display())
}

async fn listener() -> ClientListener {
    ClientListener::bind(ClientConfig {
        handshake_address: ipc("handshake"),
        input_address: ipc("input"),
        output_address: ipc("output"),
        first_engine_index: 0,
        num_engines: 1,
        routing: Routing::Aggregated(LoadBalance::RoundRobin),
        handshake_timeout: Duration::from_secs(20),
        send_timeout: Duration::from_secs(5),
    })
    .await
    .unwrap()
}

fn ready() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        max_model_len: 4096,
        disaggregation_mode: Some("encode".to_owned()),
        bootstrap_host: Some("10.0.0.9".to_owned()),
        bootstrap_port: Some(8998),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_scheduler_registers_its_request_types_and_layouts() {
    let listener = listener().await;
    let handshake = listener.handshake_address().to_owned();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_scheduler();
        EngineTransport::connect(&handshake, 0, ready, Duration::from_secs(20)).unwrap()
    });
    let client: EngineClient = listener.accept().await.unwrap();
    let transport = engine.join().unwrap();
    let registered = &client.engines()[0].ready;
    assert!(registered.takes(REQUEST_CONTROL));
    assert!(!registered.takes(REQUEST_ENCODE));
    let layouts: Vec<&str> = registered
        .positional_layouts
        .0
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(layouts.contains(&"BatchTokenIDOutSlim"), "{layouts:?}");
    assert!(layouts.contains(&"ControlReplySlim"), "{layouts:?}");
    assert_eq!(registered.bootstrap_port, Some(8998));
    // A transport closes its sockets on its own runtime, off this one.
    thread::spawn(move || drop(transport)).join().unwrap();
}

/// A frontend that goes away does not come back at the same addresses: the
/// engine stops instead of waiting for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_scheduler_stops_once_its_frontend_is_gone() {
    let listener = listener().await;
    let handshake = listener.handshake_address().to_owned();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_scheduler();
        EngineTransport::connect(&handshake, 0, ready, Duration::from_secs(20)).unwrap()
    });
    let client = listener.accept().await.unwrap();
    let mut transport = engine.join().unwrap();
    drop(client);
    thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !transport.closed() {
            assert!(
                Instant::now() < deadline,
                "the engine noticed the frontend is gone"
            );
            assert!(transport
                .receive(Some(Duration::from_millis(100)))
                .is_empty());
        }
    })
    .join()
    .unwrap();
}

/// Each rank of an attention-DP group says the group's size in its HELLO,
/// so a frontend that was not told how many engines dial it awaits them all.
#[tokio::test(flavor = "multi_thread")]
async fn a_ranks_hello_says_how_many_engines_dial_with_it() {
    let handshake_address = ipc("hello");
    let handshake = omq_tokio::Socket::new(omq_tokio::SocketType::Router, Default::default());
    handshake.bind(handshake_address.as_str()).await.unwrap();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.data_parallel_size = 4;
        ready.declare_scheduler();
        // No INIT comes back: the transport gives up once the HELLO is out.
        EngineTransport::connect(&handshake_address, 1, ready, Duration::from_millis(500))
    });
    let frames: Vec<bytes::Bytes> = handshake.recv().await.unwrap().iter().collect();
    let hello: ts_wire::ReadyMessage = ts_wire::decode_frames(&frames[1..]).unwrap();
    assert_eq!(
        hello.status.as_deref(),
        Some(ts_wire::handshake::STATUS_HELLO)
    );
    assert_eq!(hello.engine_count, Some(4));
    assert!(engine.join().unwrap().is_err());
}

/// Register as engine 0 with a frontend whose INIT names `input` and
/// `output`, waiting `init_timeout`; the result and how long it took.
async fn register_after_init(
    input: &str,
    output: &str,
    init_timeout: Duration,
) -> (Result<(), TransportError>, Duration) {
    let handshake_address = ipc("init");
    let handshake = omq_tokio::Socket::new(omq_tokio::SocketType::Router, Default::default());
    handshake.bind(handshake_address.as_str()).await.unwrap();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_scheduler();
        let started = Instant::now();
        // A transport closes its sockets on its own runtime, so one that
        // connected is dropped here, off the test's.
        let result = EngineTransport::connect(&handshake_address, 0, ready, init_timeout).map(drop);
        (result, started.elapsed())
    });
    let hello: Vec<bytes::Bytes> = handshake.recv().await.unwrap().iter().collect();
    let init = ts_wire::HandshakeInitMessage {
        addresses: ts_wire::handshake::HandshakeAddresses {
            inputs: vec![input.to_owned()],
            outputs: vec![output.to_owned()],
            ..Default::default()
        },
        parallel_config: Default::default(),
    };
    let mut reply = vec![hello[0].clone()];
    reply.extend(ts_wire::encode_frames(&init));
    handshake
        .send(omq_tokio::Message::multipart(reply))
        .await
        .unwrap();
    engine.join().unwrap()
}

/// A frontend can go away after its INIT, or name addresses nothing listens
/// on. The engine then fails to register within its init timeout instead of
/// serving a frontend that never connects, whether the input or only the
/// output finds no one.
#[tokio::test(flavor = "multi_thread")]
async fn a_frontend_that_never_connects_after_init_fails_the_registration() {
    let input = omq_tokio::Socket::new(omq_tokio::SocketType::Router, Default::default());
    let live_input = ipc("live-input");
    input.bind(live_input.as_str()).await.unwrap();
    let (nobody_input, nobody_output) = (ipc("nobody-input"), ipc("nobody-output"));
    let init_timeout = Duration::from_millis(500);
    for (input, missing) in [
        (&nobody_input, &nobody_input),
        (&live_input, &nobody_output),
    ] {
        let (result, elapsed) = register_after_init(input, &nobody_output, init_timeout).await;
        assert!(
            matches!(
                &result,
                Err(TransportError::ConnectTimeout { address, .. }) if address == missing
            ),
            "{result:?}"
        );
        assert!(elapsed < init_timeout * 4, "{elapsed:?}");
    }
    // The second engine reached the input but never the output, so it must
    // not have registered: the frontend could not notice losing it.
    assert!(input.try_recv().is_err(), "registered without an output");
}

/// The intake holds a bounded backlog, and so does the socket in front of it:
/// a frontend that keeps sending waits instead of filling the server's memory.
#[tokio::test(flavor = "multi_thread")]
async fn an_encode_server_reads_little_ahead_of_its_intake() {
    // One intake unit each, of the 1024 the intake holds.
    const MESSAGE_BYTES: usize = 60 << 10;
    let options = omq_tokio::Options::default()
        .router_mandatory(true)
        .send_hwm(1);
    let input = omq_tokio::Socket::new(omq_tokio::SocketType::Router, options);
    let output = omq_tokio::Socket::new(omq_tokio::SocketType::Pull, Default::default());
    let (input_address, output_address) = (ipc("input"), ipc("output"));
    input.bind(input_address.as_str()).await.unwrap();
    output.bind(output_address.as_str()).await.unwrap();
    let handshake_address = ipc("handshake");
    let handshake = omq_tokio::Socket::new(omq_tokio::SocketType::Router, Default::default());
    handshake.bind(handshake_address.as_str()).await.unwrap();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_encoder();
        EncodeIntake::connect(&handshake_address, 0, ready, Duration::from_secs(20)).unwrap()
    });
    let hello: Vec<bytes::Bytes> = handshake.recv().await.unwrap().iter().collect();
    let init = ts_wire::HandshakeInitMessage {
        addresses: ts_wire::handshake::HandshakeAddresses {
            inputs: vec![input_address],
            outputs: vec![output_address],
            ..Default::default()
        },
        parallel_config: Default::default(),
    };
    let mut reply = vec![hello[0].clone()];
    reply.extend(ts_wire::encode_frames(&init));
    handshake
        .send(omq_tokio::Message::multipart(reply))
        .await
        .unwrap();
    let registration: Vec<bytes::Bytes> = input.recv().await.unwrap().iter().collect();
    let intake = engine.join().unwrap();

    let message = omq_tokio::Message::multipart([
        registration[0].clone(),
        bytes::Bytes::from_static(&[ts_wire::frames::REQ_TYPE_ENCODE]),
        bytes::Bytes::from(vec![0; MESSAGE_BYTES]),
    ]);
    let mut sent = 0;
    while sent < 4096 {
        let send = input.send(message.clone());
        match tokio::time::timeout(Duration::from_secs(1), send).await {
            Ok(result) => result.unwrap(),
            Err(_) => break,
        }
        sent += 1;
    }
    // The intake closes its sockets on its own runtime, off the test's.
    thread::spawn(move || drop(intake)).join().unwrap();
    assert!((1024..1024 + 128).contains(&sent), "sent {sent}");
}

/// A frontend that is gone ends the intake, once what it sent is taken.
#[tokio::test(flavor = "multi_thread")]
async fn an_encode_intake_ends_with_its_frontend() {
    let (client, mut intake) = encoder(Duration::from_secs(10)).await;
    assert!(intake.receive(Duration::from_millis(50)).is_empty());
    assert!(!intake.ended(), "an idle frontend is not a lost one");
    drop(client);
    let ended = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !intake.ended() && Instant::now() < deadline {
            intake.receive(Duration::from_millis(50));
        }
        intake.ended()
    });
    assert!(ended.join().unwrap(), "the intake outlived its frontend");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_encode_server_dials_its_frontend_and_takes_its_encode_requests() {
    let listener = listener().await;
    let handshake = listener.handshake_address().to_owned();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_encoder();
        let limit = ts_wire::handshake::EncoderCapacity {
            items: 2,
            bytes: 1024,
        };
        EncodeIntake::connect_with_capacity(
            &handshake,
            0,
            ready,
            Duration::from_secs(20),
            Some(limit),
        )
        .unwrap()
    });
    let client = listener.accept().await.unwrap();
    let mut intake = engine.join().unwrap();
    assert!(client.engines()[0].ready.takes(REQUEST_ENCODE));

    let request = EncodeRequest {
        rid: None,
        http_worker_ipc: None,
        request_id: "item-0".to_owned(),
        bootstrap_host: "10.0.0.9".to_owned(),
        bootstrap_port: 8998,
        bootstrap_room: 41,
        items: Vec::new(),
    };
    client.encode(request.clone()).await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let received = loop {
        let received = intake.receive(Duration::from_millis(100));
        if !received.is_empty() || Instant::now() > deadline {
            break received;
        }
    };
    let [frames] = received.as_slice() else {
        panic!("one encode request, got {}", received.len());
    };
    let decoded: EncodeRequest = ts_wire::decode_frames(frames).unwrap();
    assert_eq!(decoded, request);

    // The server going away ends the client's wait on it.
    thread::spawn(move || drop(intake)).join().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while client.encode(request.clone()).await.is_ok() {
        assert!(
            Instant::now() < deadline,
            "the client noticed the server is gone"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn pixels(size: usize) -> EncodeRequest {
    EncodeRequest {
        rid: None,
        http_worker_ipc: None,
        request_id: "item".into(),
        bootstrap_host: "localhost".into(),
        bootstrap_port: 8998,
        bootstrap_room: 41,
        items: vec![ts_wire::MultimodalDataItem {
            modality: ts_wire::Modality::Image,
            hash: Some(5),
            pad_value: None,
            offsets: Some(vec![(0, 1)]),
            feature: Some(ts_wire::Tensor {
                dtype: "uint8".into(),
                shape: vec![size as i64],
                data: vec![1; size].into(),
            }),
            feature_shm: None,
            model_specific_data: ts_wire::Dict::default(),
            encoded: None,
            encoded_deepstack: None,
            encode_handshake: None,
        }],
    }
}

async fn encoder(timeout: Duration) -> (EngineClient, EncodeIntake) {
    let listener = listener().await;
    let handshake = listener.handshake_address().to_owned();
    let engine = tokio::task::spawn_blocking(move || {
        let mut ready = ready();
        ready.declare_encoder();
        let capacity = ts_wire::handshake::EncoderCapacity {
            items: 2,
            bytes: 1024,
        };
        EncodeIntake::connect_with_capacity(
            &handshake,
            0,
            ready,
            Duration::from_secs(20),
            Some(capacity),
        )
        .unwrap()
    });
    let client = listener.accept_encoder(timeout).await.unwrap();
    (client, engine.await.unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn tracked_inputs_require_support_at_registration() {
    let listener = listener().await;
    let handshake = listener.handshake_address().to_owned();
    let engine = thread::spawn(move || {
        let mut ready = ready();
        ready.declare_encoder();
        // The frontend rejects the registration and closes its sockets.
        let _ = EncodeIntake::connect(&handshake, 0, ready, Duration::from_secs(20));
    });
    assert!(matches!(
        listener.accept_encoder(Duration::from_secs(2)).await,
        Err(ts_client::Error::Handshake(reason)) if reason.contains("encode_input_window_v1")
    ));
    engine.join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_prompts_share_one_encoder_limit() {
    let (client, intake) = encoder(Duration::from_secs(10)).await;
    let held = thread::scope(|scope| {
        let threads: Vec<_> = (0..10)
            .map(|_| scope.spawn(|| client.try_reserve_inputs(&[16, 16])))
            .collect();
        threads
            .into_iter()
            .filter_map(|task| match task.join().unwrap() {
                Ok(held) => Some(held),
                Err(ts_client::InputError::Overloaded) => None,
                _ => panic!("unexpected admission error"),
            })
            .collect::<Vec<_>>()
    });
    assert_eq!(held.len(), 1);
    assert_eq!(client.pending_inputs(), Some((2, 32)));
    drop(held);
    assert_eq!(client.pending_inputs(), Some((0, 0)));
    assert!(matches!(
        client.try_reserve_inputs(&[u64::MAX, 1]),
        Err(ts_client::InputError::InputTooLarge)
    ));
    assert!(client.encode(pixels(32)).await.is_err());
    thread::spawn(move || drop(intake)).join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn encoder_credit_returns_on_receipt_even_if_the_send_waiter_is_dropped() {
    let (client, mut intake) = encoder(Duration::from_secs(10)).await;
    let request = pixels(600);
    let bytes = ts_wire::encode_frames(&request)
        .iter()
        .map(|f| f.len() as u64)
        .sum();
    let mut submission = client
        .try_reserve_inputs(&[600])
        .unwrap()
        .submit(std::slice::from_ref(&request))
        .unwrap();
    drop(submission.wait_sent());
    let received = intake.receive(Duration::from_secs(3));
    let ticket = u64::from_le_bytes(received[0][1].as_ref().try_into().unwrap());
    assert_eq!(
        ts_wire::decode_frames::<EncodeRequest>(&received[0][2..]).unwrap(),
        request
    );
    assert_eq!(client.pending_inputs(), Some((1, bytes)));
    submission.withdraw();
    let cancel = intake.receive(Duration::from_secs(3));
    assert_eq!(
        &cancel[0][0][..],
        &[ts_wire::frames::REQ_TYPE_ENCODE_WITHDRAW]
    );
    assert_eq!(cancel[0][1], received[0][1]);
    assert!(matches!(
        client.try_reserve_inputs(&[512]),
        Err(ts_client::InputError::Overloaded)
    ));
    intake.inputs_released(vec![ticket, ticket]).unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while client.pending_inputs() != Some((0, 0)) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(client.try_reserve_inputs(&[512, 512]).is_ok());
    thread::spawn(move || drop(intake)).join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn immediate_withdrawal_refunds_unsent_items_and_cancels_every_write() {
    let (client, mut intake) = encoder(Duration::from_secs(10)).await;
    for _ in 0..32 {
        let mut second = pixels(16);
        second.bootstrap_room = 42;
        let mut submission = client
            .try_reserve_inputs(&[16, 16])
            .unwrap()
            .submit(&[pixels(16), second])
            .unwrap();
        let sent = submission.wait_sent();
        submission.withdraw();
        let _ = sent.await;
        let mut writes = std::collections::HashSet::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while client.pending_inputs() != Some((0, 0)) {
            assert!(Instant::now() < deadline, "cancel left an input charged");
            for frames in intake.receive(Duration::from_millis(5)) {
                let ticket = u64::from_le_bytes(frames[1].as_ref().try_into().unwrap());
                match frames[0][0] {
                    ts_wire::frames::REQ_TYPE_ENCODE_TRACKED => assert!(writes.insert(ticket)),
                    ts_wire::frames::REQ_TYPE_ENCODE_WITHDRAW => {
                        assert!(writes.remove(&ticket));
                        intake.inputs_released(vec![ticket]).unwrap();
                    }
                    kind => panic!("unexpected message {kind}"),
                }
            }
        }
        assert!(writes.is_empty());
    }
    thread::spawn(move || drop(intake)).join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_input_can_retire_after_automatic_withdrawal() {
    let (client, mut intake) = encoder(Duration::from_millis(500)).await;
    client
        .try_reserve_inputs(&[16])
        .unwrap()
        .submit(&[pixels(16)])
        .unwrap()
        .wait_sent()
        .await
        .unwrap();
    let mut messages = intake.receive(Duration::from_secs(3));
    if messages.len() == 1 {
        messages.extend(intake.receive(Duration::from_secs(3)));
    }
    assert_eq!(messages.len(), 2);
    assert_eq!(
        &messages[1][0][..],
        &[ts_wire::frames::REQ_TYPE_ENCODE_WITHDRAW]
    );
    assert_eq!(messages[0][1], messages[1][1]);
    let ticket = u64::from_le_bytes(messages[0][1].as_ref().try_into().unwrap());
    assert_eq!(client.pending_inputs().unwrap().0, 1);
    intake.inputs_released(vec![ticket]).unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while client.pending_inputs() != Some((0, 0)) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(client.try_reserve_inputs(&[1, 1]).is_ok());
    thread::spawn(move || drop(intake)).join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_receipt_closes_the_client_without_refunding_an_outstanding_input() {
    let (client, intake) = encoder(Duration::from_millis(100)).await;
    client
        .try_reserve_inputs(&[70])
        .unwrap()
        .submit(&[pixels(70)])
        .unwrap()
        .wait_sent()
        .await
        .unwrap();
    let reason = tokio::time::timeout(Duration::from_secs(5), client.wait_closed())
        .await
        .unwrap();
    assert!(reason.to_string().contains("release timed out"));
    assert_eq!(client.pending_inputs().unwrap().0, 1);
    assert!(matches!(
        client.try_reserve_inputs(&[8]),
        Err(ts_client::InputError::Client(_))
    ));
    thread::spawn(move || drop(intake)).join().unwrap();
}
