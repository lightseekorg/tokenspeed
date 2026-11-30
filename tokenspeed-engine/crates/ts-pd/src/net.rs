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

//! The P/D control sockets: one PULL socket a rank's peers push to, and
//! PUSH sockets to the peers, one per endpoint (`DisaggManagerBase`).
//!
//! Socket I/O runs on a small Tokio runtime; the PD threads exchange
//! messages with it through channels.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, Weak,
    },
    time::Duration,
};

use bytes::Bytes;
use tokio::{net::TcpListener, runtime::Runtime};

use crate::net::zmtp::{Connection, ReceiveLimits};

mod zmtp;

/// A socket failure at startup.
#[derive(Debug, thiserror::Error)]
pub enum NetError {
    /// A socket operation failed.
    #[error("zmq: {0}")]
    Zmq(#[from] zeromq::ZmqError),
    /// The runtime did not start.
    #[error("starting the PD socket runtime: {0}")]
    Runtime(#[from] std::io::Error),
    /// The bound endpoint carries no port.
    #[error("the bound endpoint {0} has no port")]
    Port(String),
}

const OUTGOING_CAPACITY: usize = 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

// PD/EPD sockets carry metadata, not KV/embedding payloads. Bound both the
// advertised body and multipart retention before the codec buffers either.
const CONTROL_RECEIVE_LIMITS: ReceiveLimits = ReceiveLimits {
    max_frame_bytes: 64 * 1024 * 1024,
    max_message_bytes: 64 * 1024 * 1024,
    max_frames: 1024,
};

/// A control message that could not be queued. Callers must fail the
/// associated request, or retry an idempotent notification on a later poll.
#[derive(Debug, thiserror::Error)]
pub enum SendError {
    /// The destination's queue is full.
    #[error("the PD outgoing queue for {0} is full")]
    Full(String),
    /// The destination's sending task stopped.
    #[error("the PD outgoing queue for {0} stopped")]
    Closed(String),
}

struct Endpoint {
    outgoing: tokio::sync::mpsc::Sender<Message>,
    pending: Arc<Mutex<HashSet<Vec<Bytes>>>>,
}

type Endpoints = Mutex<HashMap<String, Endpoint>>;

/// The sending task owns its registry entry. Identity checking also covers a
/// closed channel being replaced before the old task finishes unwinding.
struct EndpointLease {
    address: String,
    registry: Weak<Endpoints>,
    pending: Arc<Mutex<HashSet<Vec<Bytes>>>>,
}

impl EndpointLease {
    fn remove(&self, endpoints: &mut HashMap<String, Endpoint>) {
        if endpoints
            .get(&self.address)
            .is_some_and(|endpoint| Arc::ptr_eq(&endpoint.pending, &self.pending))
        {
            endpoints.remove(&self.address);
        }
    }

    async fn next(
        &self,
        queue: &mut tokio::sync::mpsc::Receiver<Message>,
        idle: Duration,
    ) -> Option<Message> {
        match tokio::time::timeout(idle, queue.recv()).await {
            Ok(message) => message,
            Err(_) => {
                let registry = self.registry.upgrade()?;
                let mut endpoints = registry.lock().unwrap_or_else(|error| error.into_inner());
                // Enqueue uses this same lock. A message arriving at the idle
                // deadline either keeps this FIFO alive or starts a fresh one.
                match queue.try_recv() {
                    Ok(message) => Some(message),
                    Err(_) => {
                        queue.close();
                        self.remove(&mut endpoints);
                        None
                    }
                }
            }
        }
    }
}

impl Drop for EndpointLease {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            self.remove(&mut registry.lock().unwrap_or_else(|error| error.into_inner()));
        }
    }
}

/// A coalesced notification remains pending through both queueing and I/O.
/// Dropping a rejected job or a cancelled task releases that reservation too.
struct Message {
    frames: Vec<Bytes>,
    pending: Option<Arc<Mutex<HashSet<Vec<Bytes>>>>>,
}

impl Drop for Message {
    fn drop(&mut self) {
        if let Some(pending) = &self.pending {
            pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.frames);
        }
    }
}

async fn send_messages(
    lease: EndpointLease,
    mut queue: tokio::sync::mpsc::Receiver<Message>,
    io_timeout: Duration,
    idle_timeout: Duration,
) {
    let mut socket = None;
    while let Some(message) = lease.next(&mut queue, idle_timeout).await {
        if socket.is_none() {
            let connected = tokio::time::timeout(
                io_timeout,
                Connection::connect(&lease.address, CONTROL_RECEIVE_LIMITS),
            )
            .await
            .map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::TimedOut, "PD connection timed out")
            })
            .and_then(|connected| connected);
            match connected {
                Ok(push) => socket = Some(push),
                Err(error) => {
                    tracing::warn!(
                        endpoint = lease.address,
                        %error,
                        discarded = queue.len(),
                        "cannot reach a PD peer; discarding its control backlog"
                    );
                    // Delivery is best effort. Retire this failed connection
                    // as a unit instead of spending one timeout per queued job.
                    // Callers retry cancellation on their next poll.
                    queue.close();
                    return;
                }
            }
        }
        let push = socket.as_mut().expect("connected above");
        match tokio::time::timeout(io_timeout, push.send(&message.frames)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) if error.kind() == std::io::ErrorKind::InvalidData => {
                // Validation precedes every write, so the stream and queued
                // messages are still usable. Drop only the rejected message.
                tracing::warn!(
                    endpoint = lease.address,
                    %error,
                    "invalid local PD message; skipping it"
                );
            }
            result => {
                tracing::warn!(
                    endpoint = lease.address,
                    ?result,
                    discarded = queue.len(),
                    "a PD message did not go out; discarding its control backlog"
                );
                queue.close();
                return;
            }
        }
    }
}

/// The control sockets of one rank. Each destination has its own bounded
/// FIFO and I/O task, so a failed peer cannot delay another endpoint.
pub struct Sockets {
    runtime: Runtime,
    outgoing: Arc<Endpoints>,
    io_timeout: Duration,
    idle_timeout: Duration,
    port: u16,
    failure: crate::Failure,
    stopping: Arc<AtomicBool>,
}

impl Sockets {
    /// Bind the PULL socket on `host` at a port the OS picks; every message
    /// it receives goes to `incoming`, frames in order.
    pub fn start(host: &str, incoming: mpsc::Sender<Vec<Bytes>>) -> Result<Self, NetError> {
        Self::start_at(host, 0, incoming)
    }

    /// Bind the PULL socket on `host` at `port` (0: a port the OS picks).
    pub fn start_at(
        host: &str,
        port: u16,
        incoming: mpsc::Sender<Vec<Bytes>>,
    ) -> Result<Self, NetError> {
        Self::with_timeouts(host, port, incoming, IO_TIMEOUT, IDLE_TIMEOUT)
    }

    fn with_timeouts(
        host: &str,
        port: u16,
        incoming: mpsc::Sender<Vec<Bytes>>,
        io_timeout: Duration,
        idle_timeout: Duration,
    ) -> Result<Self, NetError> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("ts-pd-net")
            .enable_all()
            .build()
            .map_err(NetError::Runtime)?;
        let (listener, port) = runtime
            .block_on(async {
                let listener = TcpListener::bind((host, port)).await?;
                let port = listener.local_addr()?.port();
                Ok::<_, std::io::Error>((listener, port))
            })
            .map_err(zeromq::ZmqError::from)?;
        let failure = crate::Failure::default();
        let stopping = Arc::new(AtomicBool::new(false));
        let guard = failure.guard("PD control listener", stopping.clone());
        let task_failure = failure.clone();
        let task_stopping = stopping.clone();
        runtime.spawn(async move {
            let _guard = guard;
            if let Err(reason) =
                zmtp::serve(listener, incoming, CONTROL_RECEIVE_LIMITS, io_timeout).await
            {
                if !task_stopping.load(Ordering::Acquire) {
                    task_failure.fail(reason);
                }
            }
        });
        Ok(Self {
            runtime,
            outgoing: Arc::new(Mutex::new(HashMap::new())),
            io_timeout,
            idle_timeout,
            port,
            failure,
            stopping,
        })
    }

    /// The owning service is shutting down; its business receiver may now exit.
    pub(crate) fn stop_receiving(&self) {
        self.stopping.store(true, Ordering::Release);
    }

    /// Sticky failure of this socket's rank-wide receive service.
    pub fn failure(&self) -> crate::Failure {
        self.failure.clone()
    }

    /// The PULL socket's port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Queue a message without waiting for network I/O or queue capacity.
    pub fn send(&self, host: &str, port: u16, frames: Vec<Bytes>) -> Result<(), SendError> {
        self.enqueue(host, port, frames, false)
    }

    /// Queue an idempotent notification at most once while an identical
    /// notification is queued or being sent. A later poll can retry it.
    pub fn send_coalesced(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
    ) -> Result<(), SendError> {
        self.enqueue(host, port, frames, true)
    }

    fn enqueue(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
        coalesce: bool,
    ) -> Result<(), SendError> {
        let address = if host.contains(':') && !host.starts_with('[') {
            format!("tcp://[{host}]:{port}")
        } else {
            format!("tcp://{host}:{port}")
        };
        let mut outgoing = self.outgoing.lock().unwrap_or_else(|e| e.into_inner());
        if outgoing
            .get(&address)
            .is_some_and(|endpoint| endpoint.outgoing.is_closed())
        {
            outgoing.remove(&address);
        }
        let endpoint = outgoing.entry(address.clone()).or_insert_with(|| {
            let (sender, receiver) = tokio::sync::mpsc::channel(OUTGOING_CAPACITY);
            let pending = Arc::new(Mutex::new(HashSet::new()));
            let lease = EndpointLease {
                address: address.clone(),
                registry: Arc::downgrade(&self.outgoing),
                pending: pending.clone(),
            };
            self.runtime.spawn(send_messages(
                lease,
                receiver,
                self.io_timeout,
                self.idle_timeout,
            ));
            Endpoint {
                outgoing: sender,
                pending,
            }
        });
        let pending = if coalesce {
            if !endpoint
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(frames.clone())
            {
                return Ok(());
            }
            Some(endpoint.pending.clone())
        } else {
            None
        };
        let message = Message { frames, pending };
        endpoint.outgoing.try_send(message).map_err(|error| {
            let error = match error {
                tokio::sync::mpsc::error::TrySendError::Full(_) => SendError::Full(address),
                tokio::sync::mpsc::error::TrySendError::Closed(_) => SendError::Closed(address),
            };
            tracing::warn!(%error, "could not queue a PD control message");
            error
        })
    }
}

impl Drop for Sockets {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        // Let queued messages (a failure notice) leave before the sockets
        // close.
        self.runtime
            .block_on(async { tokio::time::sleep(std::time::Duration::from_millis(50)).await });
    }
}

/// An ASCII frame.
pub fn ascii(value: impl ToString) -> Bytes {
    Bytes::from(value.to_string())
}

/// A canonical unsigned ASCII integer frame (`_bounded_ascii_uint`).
pub fn parse_uint(frame: &[u8], maximum: u64) -> Option<u64> {
    let digits = maximum.to_string().len();
    if frame.is_empty()
        || frame.len() > digits
        || !frame.iter().all(u8::is_ascii_digit)
        || (frame.len() > 1 && frame[0] == b'0')
    {
        return None;
    }
    let value: u64 = std::str::from_utf8(frame).ok()?.parse().ok()?;
    (value <= maximum).then_some(value)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn lost_business_receiver_fails_the_service_not_just_the_connection() {
        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let failure = receiver.failure();
        drop(received);
        let mut stream = raw_push(receiver.port());
        use std::io::Write;
        stream.write_all(&[0x00, 1, b'x']).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while failure.check().is_ok() {
            assert!(
                std::time::Instant::now() < deadline,
                "receiver loss was not fatal"
            );
            std::thread::yield_now();
        }
        assert!(failure
            .check()
            .unwrap_err()
            .to_string()
            .contains("business receiver disconnected"));
    }

    #[test]
    fn orderly_socket_shutdown_does_not_publish_failure() {
        let (incoming, received) = mpsc::channel();
        let sockets = Sockets::start("127.0.0.1", incoming).unwrap();
        let failure = sockets.failure();
        sockets.stop_receiving();
        drop(received);
        let mut stream = raw_push(sockets.port());
        use std::io::Write;
        stream.write_all(&[0x00, 1, b'x']).unwrap();
        drop(sockets);
        failure.check().unwrap();
    }

    #[test]
    fn official_zeromq_push_and_pull_interoperate_with_pd() {
        use zeromq::{Socket, SocketRecv, SocketSend, ZmqMessage};

        let (incoming, received) = mpsc::channel();
        let pd = Sockets::start("127.0.0.1", incoming).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let frames = vec![
            ascii("CancelAck"),
            ascii(7),
            Bytes::new(),
            Bytes::from(vec![42u8; 65537]),
        ];
        runtime.block_on(async {
            let mut push = zeromq::PushSocket::new();
            push.connect(&format!("tcp://127.0.0.1:{}", pd.port()))
                .await
                .unwrap();
            push.send(ZmqMessage::try_from(frames.clone()).unwrap())
                .await
                .unwrap();
            assert_eq!(
                received.recv_timeout(Duration::from_secs(2)).unwrap(),
                frames
            );

            let mut pull = zeromq::PullSocket::new();
            let endpoint = pull.bind("tcp://127.0.0.1:0").await.unwrap();
            let port = endpoint
                .to_string()
                .rsplit(':')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            pd.send("127.0.0.1", port, frames.clone()).unwrap();
            let reply = tokio::time::timeout(Duration::from_secs(2), pull.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(reply.into_vec(), frames);
        });
    }

    #[test]
    fn an_oversized_outbound_handshake_retires_its_connection() {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", incoming).unwrap();
        sender
            .send("127.0.0.1", port, vec![ascii("queued")])
            .unwrap();
        let mut stream = accept_with_deadline(&listener);
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut greeting = [0u8; 64];
        stream.read_exact(&mut greeting).unwrap();
        stream.write_all(&greeting).unwrap();
        let mut header = [0u8; 2];
        stream.read_exact(&mut header).unwrap();
        let mut ready = vec![0u8; usize::from(header[1])];
        stream.read_exact(&mut ready).unwrap();
        stream.write_all(&[0x06]).unwrap();
        stream.write_all(&65537u64.to_be_bytes()).unwrap();
        assert_disconnected(&mut stream);
        wait_until(|| sender.outgoing.lock().unwrap().is_empty());
    }

    #[test]
    fn a_pushed_message_reaches_the_pull_socket() {
        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let (unused, _never) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", unused).unwrap();
        sender
            .send(
                "127.0.0.1",
                receiver.port(),
                vec![ascii(7), Bytes::from_static(b"x")],
            )
            .unwrap();
        let frames = received.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(frames, [Bytes::from_static(b"7"), Bytes::from_static(b"x")]);
    }

    fn accept_with_deadline(listener: &std::net::TcpListener) -> std::net::TcpStream {
        listener.set_nonblocking(true).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            match listener.accept() {
                Ok((stream, _)) => return stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "sender never connected"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("accept: {error}"),
            }
        }
    }

    #[test]
    fn a_blocked_destination_does_not_delay_other_control_sockets() {
        // Accept TCP but never complete ZMQ's handshake.
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let (incoming, received) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", incoming).unwrap();
        sender
            .send("127.0.0.1", port, vec![ascii("blocked")])
            .unwrap();
        let _held = accept_with_deadline(&stalled);
        let (incoming, delivered) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", incoming).unwrap();
        for label in ["registration", "manifest", "cancel"] {
            sender
                .send("127.0.0.1", healthy.port(), vec![ascii(label)])
                .unwrap();
        }
        healthy
            .send("127.0.0.1", sender.port(), vec![ascii("inbound")])
            .unwrap();
        assert_eq!(
            received.recv_timeout(Duration::from_secs(1)).unwrap(),
            vec![ascii("inbound")]
        );
        for label in ["registration", "manifest", "cancel"] {
            assert_eq!(
                delivered.recv_timeout(Duration::from_secs(1)).unwrap(),
                vec![ascii(label)]
            );
        }
    }

    #[test]
    fn queued_cancellations_are_coalesced_and_endpoint_queues_are_bounded() {
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let (incoming, _received) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", incoming).unwrap();
        sender
            .send_coalesced("127.0.0.1", port, vec![ascii("cancel")])
            .unwrap();
        let _held = accept_with_deadline(&stalled);
        for _ in 0..OUTGOING_CAPACITY * 2 {
            sender
                .send_coalesced("127.0.0.1", port, vec![ascii("cancel")])
                .unwrap();
        }
        for sequence in 0..OUTGOING_CAPACITY {
            sender
                .send("127.0.0.1", port, vec![ascii(sequence)])
                .unwrap();
        }
        assert!(matches!(
            sender.send("127.0.0.1", port, vec![ascii("overflow")]),
            Err(SendError::Full(_))
        ));
        let (incoming, delivered) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", incoming).unwrap();
        sender
            .send("127.0.0.1", healthy.port(), vec![ascii("healthy")])
            .unwrap();
        assert_eq!(
            delivered.recv_timeout(Duration::from_secs(1)).unwrap(),
            vec![ascii("healthy")]
        );
    }

    fn wait_until(mut ready: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !ready() {
            assert!(
                std::time::Instant::now() < deadline,
                "endpoint did not retire"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn idle_endpoints_release_their_tasks_and_reconnect_in_order() {
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            incoming,
            IO_TIMEOUT,
            Duration::from_millis(100),
        )
        .unwrap();
        let mut peers = Vec::new();
        let mut retired = Vec::new();
        for _ in 0..4 {
            let (incoming, received) = mpsc::channel();
            let peer = Sockets::start("127.0.0.1", incoming).unwrap();
            sender
                .send("127.0.0.1", peer.port(), vec![ascii("first")])
                .unwrap();
            let address = format!("tcp://127.0.0.1:{}", peer.port());
            retired.push(Arc::downgrade(
                &sender.outgoing.lock().unwrap()[&address].pending,
            ));
            assert_eq!(
                received.recv_timeout(Duration::from_secs(2)).unwrap(),
                vec![ascii("first")]
            );
            peers.push((peer, received));
        }
        wait_until(|| {
            sender.outgoing.lock().unwrap().is_empty()
                && retired.iter().all(|state| state.upgrade().is_none())
        });
        // The same address is recreated on demand, with one FIFO for its new messages.
        let (peer, received) = &peers[0];
        for label in ["registration", "manifest", "cancel"] {
            sender
                .send("127.0.0.1", peer.port(), vec![ascii(label)])
                .unwrap();
        }
        for label in ["registration", "manifest", "cancel"] {
            assert_eq!(
                received.recv_timeout(Duration::from_secs(2)).unwrap(),
                vec![ascii(label)]
            );
        }
    }

    #[test]
    fn a_failed_connection_discards_its_backlog_and_releases_all_reservations() {
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let address = format!("tcp://127.0.0.1:{port}");
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            incoming,
            Duration::from_secs(1),
            IDLE_TIMEOUT,
        )
        .unwrap();
        let (incoming, received) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", incoming).unwrap();
        // Retry the same dead address after retirement, proving recreation too.
        for attempt in 0..2 {
            sender
                .send_coalesced("127.0.0.1", port, vec![ascii("cancel")])
                .unwrap();
            let _held = accept_with_deadline(&stalled);
            let retired = Arc::downgrade(&sender.outgoing.lock().unwrap()[&address].pending);
            for room in 0..64 {
                sender
                    .send_coalesced("127.0.0.1", port, vec![ascii("cancel"), ascii(room)])
                    .unwrap();
            }
            sender
                .send("127.0.0.1", healthy.port(), vec![ascii(attempt)])
                .unwrap();
            assert_eq!(
                received.recv_timeout(Duration::from_secs(1)).unwrap(),
                vec![ascii(attempt)]
            );
            // One failed I/O retires the whole backlog, not 65 one-second attempts.
            wait_until(|| {
                !sender.outgoing.lock().unwrap().contains_key(&address)
                    && retired.upgrade().is_none()
            });
        }
    }

    #[test]
    fn old_task_cleanup_cannot_remove_a_replacement_endpoint() {
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let address = format!("tcp://127.0.0.1:{port}");
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            incoming,
            Duration::from_secs(1),
            IDLE_TIMEOUT,
        )
        .unwrap();
        sender
            .send_coalesced("127.0.0.1", port, vec![ascii("old")])
            .unwrap();
        let _first = accept_with_deadline(&stalled);
        let old = sender.outgoing.lock().unwrap()[&address].pending.clone();
        let retired = Arc::downgrade(&old);
        // Hold notification cleanup after the failed task closes its channel,
        // so enqueue deterministically replaces it before the lease is dropped.
        let hold = old.lock().unwrap();
        wait_until(|| {
            sender.outgoing.lock().unwrap()[&address]
                .outgoing
                .is_closed()
        });
        sender
            .send_coalesced("127.0.0.1", port, vec![ascii("replacement")])
            .unwrap();
        let replacement = Arc::downgrade(&sender.outgoing.lock().unwrap()[&address].pending);
        drop(hold);
        drop(old);
        let _second = accept_with_deadline(&stalled);
        wait_until(|| retired.upgrade().is_none());
        assert!(Arc::ptr_eq(
            &sender.outgoing.lock().unwrap()[&address].pending,
            &replacement.upgrade().unwrap(),
        ));
    }

    #[test]
    fn unsigned_frames_are_canonical() {
        assert_eq!(parse_uint(b"42", 100), Some(42));
        assert_eq!(parse_uint(b"042", 100), None);
        assert_eq!(parse_uint(b"101", 100), None);
        assert_eq!(parse_uint(b"", 100), None);
        assert_eq!(parse_uint(b"4a", 100), None);
    }

    fn raw_push(port: u16) -> std::net::TcpStream {
        let ready_body = b"\x05READY\x0bSocket-Type\x00\x00\x00\x04PUSH";
        let mut ready = vec![0x04, ready_body.len() as u8];
        ready.extend_from_slice(ready_body);
        raw_peer(port, &ready)
    }

    fn raw_peer(port: u16, ready: &[u8]) -> std::net::TcpStream {
        let stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        raw_handshake(stream, ready)
    }

    fn raw_handshake(mut stream: std::net::TcpStream, ready: &[u8]) -> std::net::TcpStream {
        use std::io::{Read, Write};
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut greeting = [0u8; 64];
        greeting[0] = 0xff;
        greeting[9] = 0x7f;
        greeting[10] = 3;
        greeting[12..16].copy_from_slice(b"NULL");
        stream.write_all(&greeting).unwrap();
        let mut server_greeting = [0u8; 64];
        stream.read_exact(&mut server_greeting).unwrap();

        stream.write_all(ready).unwrap();
        let mut header = [0u8; 2];
        stream.read_exact(&mut header).unwrap();
        assert_eq!(header[0], 0x04);
        let mut body = vec![0u8; usize::from(header[1])];
        stream.read_exact(&mut body).unwrap();
        stream
    }

    fn assert_disconnected(stream: &mut std::net::TcpStream) {
        use std::io::{ErrorKind, Read};

        match stream.read(&mut [0u8; 1]) {
            Ok(0) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
                ) => {}
            result => panic!("malformed peer was not disconnected: {result:?}"),
        }
    }

    #[test]
    fn invalid_local_messages_preserve_the_connection_and_backlog() {
        use std::io::Read;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let address = format!("tcp://127.0.0.1:{port}");
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", incoming).unwrap();
        sender
            .send("127.0.0.1", port, vec![ascii("warmup")])
            .unwrap();
        let stream = accept_with_deadline(&listener);
        // Hold the handshake so every message is queued before sending starts.
        // Shared bodies exceed the byte budgets without allocating 64 MiB.
        let chunk = Bytes::from(vec![0u8; 1 << 20]);
        for frames in [
            vec![],
            vec![Bytes::new(); CONTROL_RECEIVE_LIMITS.max_frames + 1],
            vec![chunk; CONTROL_RECEIVE_LIMITS.max_message_bytes / (1 << 20) + 1],
        ] {
            sender.send_coalesced("127.0.0.1", port, frames).unwrap();
        }
        for message in ["Cancel", "CancelAck"] {
            sender
                .send_coalesced("127.0.0.1", port, vec![ascii(message)])
                .unwrap();
        }
        let pending = sender.outgoing.lock().unwrap()[&address].pending.clone();
        assert_eq!(pending.lock().unwrap().len(), 5);

        let ready = b"\x04\x1a\x05READY\x0bSocket-Type\x00\x00\x00\x04PULL";
        let mut stream = raw_handshake(stream, ready);
        let expected = b"\x00\x06warmup\x00\x06Cancel\x00\x09CancelAck";
        let mut received = vec![0u8; expected.len()];
        stream.read_exact(&mut received).unwrap();
        assert_eq!(received, expected);
        wait_until(|| pending.lock().unwrap().is_empty());

        // A later retry also uses this stream after all reservations are freed.
        sender
            .send_coalesced("127.0.0.1", port, vec![ascii("CancelAck")])
            .unwrap();
        let mut retried = [0u8; 11];
        stream.read_exact(&mut retried).unwrap();
        assert_eq!(&retried, b"\x00\x09CancelAck");
    }

    #[test]
    fn a_send_timeout_retires_the_partial_connection_before_retry() {
        use std::io::Read;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (incoming, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            incoming,
            Duration::from_secs(1),
            IDLE_TIMEOUT,
        )
        .unwrap();
        // Stop reading after the handshake to back up the TCP send buffer.
        sender
            .send("127.0.0.1", port, vec![Bytes::from(vec![0u8; 8 << 20])])
            .unwrap();
        let ready = b"\x04\x1a\x05READY\x0bSocket-Type\x00\x00\x00\x04PULL";
        let mut stalled = raw_handshake(accept_with_deadline(&listener), ready);
        let mut header = [0u8; 9];
        stalled.read_exact(&mut header).unwrap();
        assert_eq!(header[0], 0x02);
        assert_eq!(u64::from_be_bytes(header[1..].try_into().unwrap()), 8 << 20);
        wait_until(|| sender.outgoing.lock().unwrap().is_empty());

        // The next control message must arrive on a new, fully handshaken stream.
        sender
            .send("127.0.0.1", port, vec![ascii("CancelAck")])
            .unwrap();
        let mut retried = raw_handshake(accept_with_deadline(&listener), ready);
        let mut bytes = [0u8; 11];
        retried.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"\x00\x09CancelAck");
    }

    #[test]
    fn ready_at_the_handshake_limit_allows_larger_data_frames() {
        use std::io::Write;

        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let mut body = b"\x05READY\x0bSocket-Type\x00\x00\x00\x04PUSH\x01x".to_vec();
        let metadata_len = 65536 - body.len() - 4;
        body.extend_from_slice(&(metadata_len as u32).to_be_bytes());
        body.resize(65536, b'x');
        let mut ready = vec![0x06];
        ready.extend_from_slice(&(body.len() as u64).to_be_bytes());
        ready.extend_from_slice(&body);
        let mut stream = raw_peer(receiver.port(), &ready);

        let payload = vec![42u8; 65537];
        stream.write_all(&[0x02]).unwrap();
        stream
            .write_all(&(payload.len() as u64).to_be_bytes())
            .unwrap();
        stream.write_all(&payload).unwrap();
        assert_eq!(
            received.recv_timeout(Duration::from_secs(2)).unwrap(),
            vec![Bytes::from(payload)]
        );
    }

    #[test]
    fn receive_limits_apply_before_the_ready_handshake() {
        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let mut header = vec![0x06];
        header.extend_from_slice(&65537u64.to_be_bytes());
        let mut stream = raw_peer(receiver.port(), &header);
        assert_disconnected(&mut stream);
        let (unused, _) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", unused).unwrap();
        healthy
            .send(
                "127.0.0.1",
                receiver.port(),
                vec![ascii("after bad handshake")],
            )
            .unwrap();
        assert_eq!(
            received.recv_timeout(Duration::from_secs(2)).unwrap(),
            vec![ascii("after bad handshake")]
        );
    }

    #[test]
    fn invalid_frames_disconnect_only_the_offending_peer() {
        use std::io::Write;

        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let (unused, _) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", unused).unwrap();
        let mut attacks = vec![b"CancelAck".to_vec()];
        for length in [
            CONTROL_RECEIVE_LIMITS.max_frame_bytes as u64 + 1,
            u64::from_be_bytes(*b"ancelAck"),
            u64::MAX,
        ] {
            let mut bytes = vec![0x02];
            bytes.extend_from_slice(&length.to_be_bytes());
            attacks.push(bytes);
        }
        attacks.push([0x01, 0x00].repeat(CONTROL_RECEIVE_LIMITS.max_frames + 1));
        for (attempt, bytes) in attacks.into_iter().enumerate() {
            let mut stream = raw_push(receiver.port());
            stream.write_all(&bytes).unwrap();
            // EOF/reset, not a timeout: the header is rejected without waiting
            // for its claimed body and the malformed message is never delivered.
            assert_disconnected(&mut stream);
            let ack = crate::wire::cancellation_ack_frames(attempt as u64, "test-cache", 0);
            healthy
                .send("127.0.0.1", receiver.port(), ack.clone())
                .unwrap();
            assert_eq!(received.recv_timeout(Duration::from_secs(2)).unwrap(), ack);
            receiver.failure().check().unwrap();
        }
    }

    #[test]
    fn a_truncated_peer_stream_does_not_close_the_pull_socket() {
        use std::io::Write;

        let (incoming, received) = mpsc::channel();
        let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
        let (unused, _) = mpsc::channel();
        let healthy = Sockets::start("127.0.0.1", unused).unwrap();

        // Complete a ZMTP 3.0 NULL + PUSH READY handshake over raw TCP, then
        // send a truncated message frame and drop the stream so `PullSocket`
        // observes a truncated frame error.
        {
            let mut stream = raw_push(receiver.port());

            // Claim a 10-byte message frame but only transmit 2 bytes before EOF.
            stream.write_all(&[0x00, 10, b'h', b'i']).unwrap();
            stream.flush().unwrap();
        }

        for label in ["after-trunc-1", "after-trunc-2"] {
            healthy
                .send("127.0.0.1", receiver.port(), vec![ascii(label)])
                .unwrap();
            assert_eq!(
                received.recv_timeout(Duration::from_secs(2)).unwrap(),
                vec![ascii(label)]
            );
        }
    }
}
