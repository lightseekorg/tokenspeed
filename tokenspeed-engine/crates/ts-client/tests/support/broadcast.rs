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

//! Actual client state and sockets exercise cancellation of its owned send turn.

use super::*;

#[path = "../common/mod.rs"]
mod common;

#[tokio::test]
async fn an_interrupted_partial_broadcast_closes_the_client() {
    let handshake = common::ipc_address("interrupted-broadcast");
    let config = ClientConfig {
        handshake_address: handshake.clone(),
        input_address: common::ipc_address("input"),
        output_address: common::ipc_address("output"),
        first_engine_index: 0,
        num_engines: 2,
        routing: Routing::Aggregated(LoadBalance::RoundRobin),
        handshake_timeout: Duration::from_secs(5),
        send_timeout: Duration::from_secs(5),
    };
    let connecting = tokio::spawn(EngineClient::connect(config));
    let mut first = common::start(&handshake, 0, 0, 2);
    let mut second = common::start(&handshake, 1, 1, 2);
    let client = connecting.await.unwrap().unwrap();
    let control = ControlRequest::FlushCache(ts_wire::control::FlushCacheReqInput {
        rid: None,
        http_worker_ipc: None,
    });
    let guard = ControlBroadcast {
        shared: &client.shared,
        _turn: client.shared.control_broadcast.lock().await,
        completed: false,
    };
    client
        .shared
        .send(
            0,
            EngineRequest::Control(Box::new(control.clone())).to_frames(),
        )
        .await
        .unwrap();
    assert_eq!(
        first.next_received().await,
        EngineRequest::Control(Box::new(control.clone()))
    );
    assert!(second.received.try_recv().is_err());
    // Cancelling the async send future or returning its socket error drops
    // this same production guard before its complete transition.
    drop(guard);
    let error = client.control(control).await.unwrap_err();
    assert!(
        matches!(error, Error::Unavailable(StreamError::Transport(message))
        if message.contains("did not reach every engine"))
    );
    let request = TokenizedGenerateReqInput::new("after-interrupted-broadcast", Default::default());
    assert!(matches!(
        client.generate(request).await,
        Err(Error::Unavailable(_))
    ));
}
