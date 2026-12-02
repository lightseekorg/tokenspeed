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

//! The replica's peer endpoint: one PULL socket every other replica pushes
//! requests and replies to, and PUSH sockets to them (`ts_pd::Sockets`). A message to rank 0
//! has two frames: kind and encoded request or reply. A suffixed endpoint adds
//! a leading four-byte big-endian destination rank. The public listener removes
//! this frame before delivery to the destination replica.

use std::sync::mpsc;

use bytes::Bytes;
use ts_pd::{NetError, SendError, Sockets};

const REQUEST: &[u8] = b"q";
const REPLY: &[u8] = b"r";

/// The endpoint.
pub struct PeerNet {
    sockets: Sockets,
}

/// A `host:port` that does not parse.
#[derive(Debug, thiserror::Error)]
#[error("the peer endpoint {0:?} is not host:port")]
pub struct BadEndpoint(pub String);

/// `host:port`, an IPv6 host in brackets, as its parts.
pub fn split_endpoint(endpoint: &str) -> Result<(&str, u16), BadEndpoint> {
    let bad = || BadEndpoint(endpoint.to_owned());
    let (host, port) = endpoint.rsplit_once(':').ok_or_else(bad)?;
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    if host.is_empty() {
        return Err(bad());
    }
    Ok((host, port.parse().map_err(|_| bad())?))
}

/// `host:port`, an IPv6 host in brackets: what [`split_endpoint`] takes.
pub fn join_endpoint(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// A message the endpoint could not queue.
#[derive(Debug, thiserror::Error)]
pub enum PeerSendError {
    /// The destination does not parse.
    #[error(transparent)]
    Endpoint(#[from] BadEndpoint),
    /// The outgoing queue refused it.
    #[error(transparent)]
    Queue(#[from] SendError),
}

impl PeerNet {
    /// Bind the endpoint on `host` at `port` (0: the OS picks); every message
    /// it receives goes to `incoming`.
    pub fn start(
        host: &str,
        port: u16,
        incoming: mpsc::Sender<Vec<Bytes>>,
    ) -> Result<Self, NetError> {
        Ok(Self {
            sockets: Sockets::start_at(host, port, incoming)?,
        })
    }

    /// The bound port.
    pub fn port(&self) -> u16 {
        self.sockets.port()
    }

    /// Route a peer message to its replica leader.
    pub fn versioned(
        &self,
        endpoint: &str,
        message: &super::v1::Message,
    ) -> Result<(), PeerSendError> {
        self.send(
            endpoint,
            if message.reply() { REPLY } else { REQUEST },
            message.encode(),
        )
    }

    fn send(
        &self,
        endpoint: &str,
        kind: &'static [u8],
        payload: Vec<u8>,
    ) -> Result<(), PeerSendError> {
        let mut frames = Vec::with_capacity(3);
        let address = if let Some((address, rank)) = endpoint.split_once('/') {
            let rank: u32 = rank.parse().map_err(|_| BadEndpoint(endpoint.to_owned()))?;
            frames.push(Bytes::copy_from_slice(&rank.to_be_bytes()));
            address
        } else {
            endpoint
        };
        let (host, port) = split_endpoint(address)?;
        frames.extend([Bytes::from_static(kind), Bytes::from(payload)]);
        Ok(self.sockets.send(host, port, frames)?)
    }

    /// Deliver to a node-local replica through its private loopback socket.
    pub(super) fn forward(&self, port: u16, frames: Vec<Bytes>) -> Result<(), SendError> {
        self.sockets.send("127.0.0.1", port, frames)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::v1::Message;

    use super::*;

    #[test]
    fn endpoints_join_and_split_back() {
        assert_eq!(join_endpoint("10.0.0.2", 7100), "10.0.0.2:7100");
        assert_eq!(join_endpoint("::1", 7100), "[::1]:7100");
        assert_eq!(
            split_endpoint(&join_endpoint("::1", 7100)).unwrap(),
            ("::1", 7100)
        );
    }

    #[test]
    fn endpoints_split_with_and_without_brackets() {
        assert_eq!(split_endpoint("10.0.0.2:7100").unwrap(), ("10.0.0.2", 7100));
        assert_eq!(split_endpoint("[::1]:7100").unwrap(), ("::1", 7100));
        assert!(split_endpoint("10.0.0.2").is_err());
        assert!(split_endpoint(":7100").is_err());
        assert!(split_endpoint("host:port").is_err());
    }

    #[test]
    fn a_request_reaches_the_other_endpoint() {
        let (incoming, received) = mpsc::channel();
        let holder = PeerNet::start("127.0.0.1", 0, incoming).unwrap();
        let (unused, _) = mpsc::channel();
        let reader = PeerNet::start("127.0.0.1", 0, unused).unwrap();
        let request = Message::LayoutReq(3, format!("127.0.0.1:{}", reader.port()));
        reader
            .versioned(&format!("127.0.0.1:{}", holder.port()), &request)
            .unwrap();
        let frames = received.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(frames[0].as_ref(), REQUEST);
        assert_eq!(Message::decode(&frames[1], false), Some(request));
    }
}
