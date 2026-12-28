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

//! The frontend side of the startup handshake (see [`ts_wire::handshake`]).

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use bytes::Bytes;
use omq_tokio::{Message, Options, Socket, SocketType};
use tokio::{
    sync::watch,
    time::{timeout_at, Instant},
};
use tracing::{debug, info};
use ts_wire::{
    decode_bytes, encode_frames,
    handshake::{EncoderCapacity, EncoderInit, EncoderReady, STATUS_HELLO, STATUS_READY},
    Dict, EngineCoreReadyResponse, HandshakeAddresses, HandshakeInitMessage, ReadyMessage,
};

use crate::{
    config::ClientConfig,
    error::{Error, Result},
};

/// An engine that completed the handshake.
#[derive(Debug, Clone)]
pub struct EngineInfo {
    /// The engine's index (its routing identity).
    pub index: u16,
    /// The configuration it registered with.
    pub ready: EngineCoreReadyResponse,
}

/// The frontend sockets, bound, before any engine has connected.
pub(crate) struct Bound {
    /// The handshake address as bound, with the port the OS chose for `:0`.
    pub handshake_address: String,
    handshake: Socket,
    input: Socket,
    output: Socket,
    addresses: HandshakeAddresses,
    expected: BTreeSet<u16>,
}

/// Bound sockets with every expected engine registered.
pub(crate) struct Connected {
    pub encoder_capacity: Option<EncoderCapacity>,
    pub engines: Vec<EngineInfo>,
    pub input: Socket,
    pub output: Socket,
    /// The connections of `output`, one per engine.
    pub output_connections: Vec<u64>,
}

/// The live connections of the output socket at one point.
#[derive(Debug, Default)]
struct Outputs {
    /// The socket's connection generation, read before `live`.
    generation: u64,
    /// Connection ids, one per engine that connected.
    live: Vec<u64>,
}

/// How long the input socket keeps sending the messages it accepted once the
/// client is dropped.
const INPUT_LINGER: Duration = Duration::from_secs(5);

/// Options for the sockets engines connect to. Engine messages carry one aux
/// frame per tensor, so the part count is not capped. Engines are trusted:
/// a size limit lets each large body be allocated once, at its announced
/// size, instead of grown as it arrives.
fn engine_options() -> Options {
    Options::default()
        .max_message_parts(None)
        .max_message_size(usize::MAX)
}

/// Bind the frontend sockets.
pub(crate) async fn bind(config: &ClientConfig) -> Result<Bound> {
    let last_index = u32::from(config.first_engine_index) + u32::from(config.num_engines);
    if config.num_engines == 0 || last_index > u32::from(u16::MAX) + 1 {
        return Err(Error::Handshake(format!(
            "engine indices {}..{last_index} are empty or exceed the two-byte identity",
            config.first_engine_index
        )));
    }
    let expected: BTreeSet<u16> = (config.first_engine_index..=(last_index - 1) as u16).collect();

    let handshake = Socket::new(SocketType::Router, engine_options());
    let handshake_address = handshake
        .bind(config.handshake_address.as_str())
        .await?
        .to_string();
    // Sends to an engine the socket does not know fail rather than vanish.
    let input = Socket::new(
        SocketType::Router,
        engine_options().router_mandatory(true).linger(INPUT_LINGER),
    );
    let input_address = input.bind(config.input_address.as_str()).await?.to_string();
    let output = Socket::new(SocketType::Pull, engine_options());
    let output_address = output
        .bind(config.output_address.as_str())
        .await?
        .to_string();
    info!(
        handshake = %handshake_address,
        input = %input_address,
        output = %output_address,
        engines = ?expected,
        "frontend sockets bound"
    );

    let addresses = HandshakeAddresses {
        inputs: vec![input_address],
        outputs: vec![output_address],
        coordinator_input: None,
        coordinator_output: None,
        frontend_stats_publish_address: None,
    };
    Ok(Bound {
        handshake_address,
        handshake,
        input,
        output,
        addresses,
        expected,
    })
}

/// Complete the handshake with every expected engine. An engine that leaves
/// meanwhile fails it at once: the others may take long to start.
pub(crate) async fn accept(
    bound: Bound,
    config: &ClientConfig,
    reserve_inputs: bool,
) -> Result<Connected> {
    let output = bound.output.clone();
    let (publish, outputs) = watch::channel(Outputs::default());
    tokio::select! {
        biased;
        error = output_lost(&output, publish) => Err(error),
        connected = register(bound, config, reserve_inputs, outputs) => connected,
    }
}

/// The handshake itself. `outputs` follows the connections of the output
/// socket.
async fn register(
    bound: Bound,
    config: &ClientConfig,
    reserve_inputs: bool,
    mut outputs: watch::Receiver<Outputs>,
) -> Result<Connected> {
    let deadline = Instant::now() + config.handshake_timeout;
    let Bound {
        handshake,
        input,
        output,
        addresses,
        expected,
        ..
    } = bound;

    let init = if reserve_inputs {
        encode_frames(&EncoderInit {
            addresses,
            encode_input_window_v1: true,
        })
    } else {
        encode_frames(&HandshakeInitMessage {
            addresses,
            parallel_config: Dict::default(),
        })
    };
    let mut encoder_capacity = None;
    // HELLO, then INIT from us, then READY, per engine; engines interleave.
    let mut awaiting_hello = expected.clone();
    let mut awaiting_ready = expected.clone();
    while !awaiting_ready.is_empty() {
        let message = recv_before(&handshake, deadline, config, "READY", &awaiting_ready).await?;
        let (index, payload) = engine_message(message, &expected)?;
        let status: ReadyMessage = decode_bytes(&payload)?;
        match status.status.as_deref() {
            Some(STATUS_HELLO) => {
                if !awaiting_hello.remove(&index) {
                    return Err(Error::Handshake(format!("engine {index} sent HELLO twice")));
                }
                let reply = Message::multipart(
                    std::iter::once(Bytes::copy_from_slice(&index.to_le_bytes()))
                        .chain(init.iter().cloned()),
                );
                handshake.send(reply).await?;
                debug!(engine = index, "sent INIT");
            }
            Some(STATUS_READY) => {
                if awaiting_hello.contains(&index) || !awaiting_ready.remove(&index) {
                    return Err(Error::Handshake(format!(
                        "engine {index} sent READY out of order"
                    )));
                }
                if reserve_inputs {
                    let ready: EncoderReady = decode_bytes(&payload)?;
                    encoder_capacity = ready.encode_input_window_v1;
                }
                debug!(engine = index, "engine READY");
            }
            other => {
                return Err(Error::Handshake(format!(
                    "engine {index} sent unknown status {other:?}"
                )))
            }
        }
    }

    // Each engine then registers its configuration on the input socket.
    let mut registered: BTreeMap<u16, EngineCoreReadyResponse> = BTreeMap::new();
    while registered.len() < expected.len() {
        let pending: BTreeSet<u16> = expected
            .iter()
            .filter(|index| !registered.contains_key(index))
            .copied()
            .collect();
        let message = recv_before(&input, deadline, config, "registration", &pending).await?;
        let (index, payload) = engine_message(message, &expected)?;
        let ready: EngineCoreReadyResponse = decode_bytes(&payload)?;
        check_rank(config, index, &ready)?;
        if registered.insert(index, ready).is_some() {
            return Err(Error::Handshake(format!("engine {index} registered twice")));
        }
    }
    // An engine is lost when its output connection ends, so wait for each.
    let every_output = every_output(&output, &mut outputs, expected.len());
    let output_connections = match timeout_at(deadline, every_output).await {
        Ok(connections) => connections?,
        Err(_) => {
            return Err(Error::HandshakeTimeout {
                stage: "output connection",
                pending: Vec::new(),
                timeout: config.handshake_timeout,
            })
        }
    };
    info!(engines = registered.len(), "all engines registered");

    Ok(Connected {
        encoder_capacity,
        engines: registered
            .into_iter()
            .map(|(index, ready)| EngineInfo { index, ready })
            .collect(),
        input,
        output,
        output_connections,
    })
}

/// Wait for `engines` live output connections and return their ids. A snapshot
/// the socket has moved on from does not count: a connection may have ended.
async fn every_output(
    output: &Socket,
    outputs: &mut watch::Receiver<Outputs>,
    engines: usize,
) -> Result<Vec<u64>> {
    let complete = outputs
        .wait_for(|outputs| {
            outputs.live.len() >= engines && outputs.generation == output.connections_generation()
        })
        .await;
    match complete {
        Ok(outputs) => Ok(outputs.live.clone()),
        // The other side ends only with the handshake.
        Err(_) => Err(Error::Handshake("the output socket closed".to_owned())),
    }
}

/// Publish the output socket's connections whenever they change. Returns once
/// one of them ended, or the socket fails.
///
/// The generation of a new socket advances once per connection, and again when
/// one ends. So it exceeds the live count once any connection was lost, even
/// one that came and went between two snapshots.
async fn output_lost(output: &Socket, publish: watch::Sender<Outputs>) -> Error {
    loop {
        let generation = output.connections_generation();
        let connections = match output.connections().await {
            Ok(connections) => connections,
            Err(error) => return error.into(),
        };
        let live: Vec<u64> = connections
            .iter()
            .filter(|connection| !connection.ended)
            .map(|connection| connection.connection_id)
            .collect();
        if generation > live.len() as u64 {
            return Error::Handshake(
                "an engine closed its output connection before the handshake was complete"
                    .to_owned(),
            );
        }
        publish.send_replace(Outputs { generation, live });
        if let Err(error) = output.connections_changed(generation).await {
            return error.into();
        }
    }
}

async fn recv_before(
    socket: &Socket,
    deadline: Instant,
    config: &ClientConfig,
    stage: &'static str,
    pending: &BTreeSet<u16>,
) -> Result<Message> {
    match timeout_at(deadline, socket.recv()).await {
        Ok(message) => Ok(message?),
        Err(_) => Err(Error::HandshakeTimeout {
            stage,
            pending: pending.iter().copied().collect(),
            timeout: config.handshake_timeout,
        }),
    }
}

/// Split a ROUTER message into the sending engine's index and its payload.
fn engine_message(message: Message, expected: &BTreeSet<u16>) -> Result<(u16, Bytes)> {
    let frames: Vec<Bytes> = message.iter().collect();
    let [identity, payload] = frames.as_slice() else {
        return Err(Error::Handshake(format!(
            "expected an identity and a payload, got {} frames",
            frames.len()
        )));
    };
    let index = match identity.as_ref() {
        [low, high] => u16::from_le_bytes([*low, *high]),
        other => {
            return Err(Error::Handshake(format!(
                "peer identity {other:02x?} is not a two-byte engine index"
            )))
        }
    };
    if !expected.contains(&index) {
        return Err(Error::Handshake(format!(
            "unexpected engine {index}; expecting {expected:?}"
        )));
    }
    Ok((index, payload.clone()))
}

/// Every engine must report the DP layout the client was configured for.
fn check_rank(config: &ClientConfig, index: u16, ready: &EngineCoreReadyResponse) -> Result<()> {
    let rank = i64::from(index - config.first_engine_index);
    if ready.data_parallel_size != i64::from(config.num_engines) || ready.data_parallel_rank != rank
    {
        return Err(Error::Handshake(format!(
            "engine {index} reports DP rank {} of {}, expected rank {rank} of {}",
            ready.data_parallel_rank, ready.data_parallel_size, config.num_engines
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tokio::time::timeout;

    use super::*;

    /// A bound output socket and an engine's connection to it.
    async fn connected_output() -> (Socket, Socket) {
        let output = Socket::new(SocketType::Pull, engine_options());
        let address = output.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
        let engine = Socket::new(SocketType::Push, Options::default());
        engine.connect(address.as_str()).await.unwrap();
        output
            .wait_connected(1, Duration::from_secs(30))
            .await
            .unwrap();
        (output, engine)
    }

    /// Close the engine's socket and wait until `output` has noticed.
    async fn leave(output: &Socket, engine: Socket) {
        let seen = output.connections_generation();
        engine.close().await.unwrap();
        timeout(Duration::from_secs(30), output.connections_changed(seen))
            .await
            .expect("the output socket noticed")
            .unwrap();
    }

    #[tokio::test]
    async fn an_engine_that_left_before_the_first_look_is_lost() {
        let (output, engine) = connected_output().await;
        leave(&output, engine).await;
        let (publish, _outputs) = watch::channel(Outputs::default());
        let error = timeout(Duration::from_secs(30), output_lost(&output, publish))
            .await
            .expect("the loss is noticed");
        assert!(matches!(error, Error::Handshake(_)), "{error}");
    }

    #[tokio::test]
    async fn an_outdated_snapshot_does_not_complete_the_handshake() {
        let (output, engine) = connected_output().await;
        let current = Outputs {
            generation: output.connections_generation(),
            live: vec![output.connections().await.unwrap()[0].connection_id],
        };
        let (_publish, mut outputs) = watch::channel(current);
        // A zero timeout still polls once.
        let ids = timeout(Duration::ZERO, every_output(&output, &mut outputs, 1)).await;
        assert_eq!(ids.expect("the snapshot is current").unwrap().len(), 1);
        leave(&output, engine).await;
        let ids = timeout(Duration::ZERO, every_output(&output, &mut outputs, 1)).await;
        assert!(ids.is_err(), "accepted {ids:?}");
    }
}
