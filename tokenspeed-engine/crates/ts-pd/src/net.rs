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
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, Weak,
    },
    time::Duration,
};

use bytes::Bytes;
use tokio::{net::TcpListener, runtime::Runtime};

use crate::net::zmtp::{Connection, ReceiveLimits};

mod zmtp;

use crate::ready::{
    ControlMessageIdentity, ControlOperationIdentity, ControlSendCompletion, ControlSendTicket,
};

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
    generation: u64,
    control_jobs: Arc<AtomicUsize>,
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

fn next_diagnostic_id(counter: &AtomicU64) -> u64 {
    // Preserve the checked update and the crate's Rust 1.85 compatibility.
    let mut value = counter.load(Ordering::Relaxed);
    loop {
        let next = value
            .checked_add(1)
            .expect("PD diagnostic identity exhausted");
        match counter.compare_exchange_weak(value, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(previous) => return previous,
            Err(current) => value = current,
        }
    }
}

/// This identity outlives enqueue and moves with the message through socket I/O.
struct MessageTrace {
    endpoint: String,
    local_control_endpoint: String,
    endpoint_generation: u64,
    job_id: u64,
    wire_family: &'static str,
    identity: Option<ControlMessageIdentity>,
}

impl MessageTrace {
    fn record(
        &self,
        event: &'static str,
        phase: &'static str,
        failed_current: Option<u64>,
        queued_backlog_sample: Option<usize>,
    ) {
        let identity = self.identity.as_ref();
        let mut query_epoch = None;
        let mut rid = None;
        let mut request_generation = None;
        let mut residency_id = None;
        let mut ready_generation = None;
        let mut claim_id = None;
        let mut landing_id = None;
        let mut executor_id = None;
        let mut reservation_id = None;
        let operation_kind = match identity.map(|identity| &identity.operation) {
            Some(ControlOperationIdentity::Query { epoch }) => {
                query_epoch = Some(*epoch);
                "Query"
            }
            Some(ControlOperationIdentity::Offer {
                epoch,
                rid: request,
                request_generation: generation,
                residency_id: residency,
                ready_generation: ready,
            }) => {
                query_epoch = Some(*epoch);
                rid = Some(request.as_str());
                request_generation = Some(*generation);
                residency_id = Some(*residency);
                ready_generation = Some(*ready);
                "Offer"
            }
            Some(ControlOperationIdentity::Preparation {
                epoch,
                rid: request,
                request_generation: generation,
                residency_id: residency,
                ready_generation: ready,
                landing_id: landing,
                target_id: target,
                ..
            }) => {
                query_epoch = Some(*epoch);
                rid = Some(request.as_str());
                request_generation = Some(*generation);
                residency_id = Some(*residency);
                ready_generation = Some(*ready);
                landing_id = Some(landing.as_str());
                executor_id = Some(target.as_str());
                "Preparation"
            }
            Some(ControlOperationIdentity::Handoff(id)) => {
                rid = Some(id.rid.as_str());
                request_generation = Some(id.request_generation);
                residency_id = Some(id.residency_id);
                ready_generation = Some(id.ready_generation);
                claim_id = Some(id.claim_id.as_str());
                landing_id = Some(id.landing_id.as_str());
                executor_id = Some(id.executor_id.as_str());
                reservation_id = Some(id.reservation_id);
                "Handoff"
            }
            Some(ControlOperationIdentity::PeerLifecycle { .. }) => "PeerLifecycle",
            Some(ControlOperationIdentity::Unclassified) | None => "Unclassified",
        };
        tracing::debug!(
            event,
            endpoint = %self.endpoint,
            local_control_endpoint = %self.local_control_endpoint,
            endpoint_generation = self.endpoint_generation,
            job_id = self.job_id,
            phase,
            failed_current,
            queued_backlog_sample,
            wire_family = self.wire_family,
            identity_present = identity.is_some(),
            message_kind = identity.map(|identity| identity.kind.as_str()).unwrap_or("Unclassified"),
            operation_kind,
            sender_instance = identity.map(|identity| identity.sender.instance.as_str()),
            sender_host = identity.map(|identity| identity.sender.host.as_str()),
            sender_port = identity.map(|identity| identity.sender.port),
            recipient_instance = identity.and_then(|identity| identity.recipient_instance.as_deref()),
            payload_sha256 = identity.map(|identity| identity.payload_sha256.as_str()),
            query_epoch,
            rid,
            request_generation,
            residency_id,
            ready_generation,
            claim_id,
            landing_id,
            executor_id,
            reservation_id,
            preparation_landing_id=identity.and_then(|identity| identity.preparation()).map(|value| value.0),
            preparation_target_id=identity.and_then(|identity| identity.preparation()).map(|value| value.1),
            preparation_deadline_unix_ms=identity.and_then(|identity| identity.preparation()).map(|value| value.2),
            "PD control message lifecycle"
        );
    }
}

enum MessageState {
    Queued,
    Sending,
    Completed,
    Rejected,
}

/// A coalesced notification remains pending through both queueing and I/O.
/// Dropping a rejected job or a cancelled task releases that reservation too.
struct Message {
    frames: Vec<Bytes>,
    pending: Option<Arc<Mutex<HashSet<Vec<Bytes>>>>>,
    trace: Arc<MessageTrace>,
    state: MessageState,
    // Own this queued/in-flight control reservation until the message drops.
    _control_job: Option<ControlJob>,
    control_completion: Option<ControlSendCompletion>,
}

impl Message {
    fn complete_control(&mut self, result: Result<(), String>) {
        if let Some(mut completion) = self.control_completion.take() {
            completion.complete(result);
        }
    }
}

/// The real queued or in-flight message owns this pending-control count.
struct ControlJob(Arc<AtomicUsize>);

impl ControlJob {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        let mut count = counter.load(Ordering::Acquire);
        loop {
            let next = count
                .checked_add(1)
                .expect("bounded PD control job count overflowed");
            match counter.compare_exchange_weak(count, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(current) => count = current,
            }
        }
        Self(counter.clone())
    }
}

impl Drop for ControlJob {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for Message {
    fn drop(&mut self) {
        if let Some(pending) = &self.pending {
            pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.frames);
        }
        match self.state {
            MessageState::Queued => {
                self.trace
                    .record("pd_net_discarded", "queued", Some(0), None);
            }
            MessageState::Sending => {
                self.trace
                    .record("pd_net_current_abandoned", "in_flight", Some(1), None);
            }
            MessageState::Completed | MessageState::Rejected => {}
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
    while let Some(mut message) = lease.next(&mut queue, idle_timeout).await {
        message.state = MessageState::Sending;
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
                    message.complete_control(Err("PD control connect failed".into()));
                    let queued_backlog_sample = queue.len();
                    message.state = MessageState::Completed;
                    message.trace.record(
                        "pd_net_send_failed",
                        "connect",
                        Some(1),
                        Some(queued_backlog_sample),
                    );
                    let identity = message.trace.identity.as_ref();
                    let claim = identity.and_then(|identity| identity.handoff());
                    tracing::warn!(
                        event="pd_net_send_warning", phase="connect", failed_current=1_u64,
                        queued_backlog_sample,
                        endpoint = lease.address,
                        local_control_endpoint=message.trace.local_control_endpoint,
                        wire_family=message.trace.wire_family,
                        message_kind=identity.map(|identity| identity.kind.as_str()),
                        sender_instance=identity.map(|identity| identity.sender.instance.as_str()),
                        sender_host=identity.map(|identity| identity.sender.host.as_str()),
                        sender_port=identity.map(|identity| identity.sender.port),
                        recipient_instance=identity.and_then(|identity| identity.recipient_instance.as_deref()),
                        payload_sha256=identity.map(|identity| identity.payload_sha256.as_str()),
                        query_epoch=identity.and_then(|identity| identity.epoch()),
                        rid=identity.and_then(|identity| identity.rid()),
                        request_generation=identity.and_then(|identity| identity.request_generation()),
                        ready_generation=identity.and_then(|identity| identity.ready_generation()),
                        residency_id=identity.and_then(|identity| identity.residency_id()),
                        claim_id=claim.map(|id| id.claim_id.as_str()), landing_id=claim.map(|id| id.landing_id.as_str()),
                        executor_id=claim.map(|id| id.executor_id.as_str()), reservation_id=claim.map(|id| id.reservation_id),
                        preparation_landing_id=identity.and_then(|identity| identity.preparation()).map(|value| value.0),
                        preparation_target_id=identity.and_then(|identity| identity.preparation()).map(|value| value.1),
                        preparation_deadline_unix_ms=identity.and_then(|identity| identity.preparation()).map(|value| value.2),
                        job_id = message.trace.job_id,
                        endpoint_generation = message.trace.endpoint_generation,
                        %error,
                        discarded = queued_backlog_sample,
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
            Ok(Ok(())) => {
                message.complete_control(Ok(()));
                message.state = MessageState::Completed;
                // This proves local socket send completion, not peer processing.
                message
                    .trace
                    .record("pd_net_local_send_ok", "send", Some(0), None);
            }
            Ok(Err(error)) if error.kind() == std::io::ErrorKind::InvalidData => {
                message.complete_control(Err("invalid PD control frames".into()));
                message.state = MessageState::Completed;
                message
                    .trace
                    .record("pd_net_invalid_message", "encode", Some(1), None);
                // Validation precedes every write, so the stream and queued
                // messages are still usable. Drop only the rejected message.
                tracing::warn!(
                    endpoint = lease.address,
                    %error,
                    "invalid local PD message; skipping it"
                );
            }
            result => {
                message.complete_control(Err("PD control send failed".into()));
                let queued_backlog_sample = queue.len();
                message.state = MessageState::Completed;
                message.trace.record(
                    "pd_net_send_failed",
                    "send",
                    Some(1),
                    Some(queued_backlog_sample),
                );
                let identity = message.trace.identity.as_ref();
                let claim = identity.and_then(|identity| identity.handoff());
                tracing::warn!(
                    event = "pd_net_send_warning",
                    phase = "send",
                    failed_current = 1_u64,
                    queued_backlog_sample,
                    endpoint = lease.address,
                    local_control_endpoint = message.trace.local_control_endpoint,
                    wire_family = message.trace.wire_family,
                    message_kind = identity.map(|identity| identity.kind.as_str()),
                    sender_instance = identity.map(|identity| identity.sender.instance.as_str()),
                    sender_host = identity.map(|identity| identity.sender.host.as_str()),
                    sender_port = identity.map(|identity| identity.sender.port),
                    recipient_instance =
                        identity.and_then(|identity| identity.recipient_instance.as_deref()),
                    payload_sha256 = identity.map(|identity| identity.payload_sha256.as_str()),
                    query_epoch = identity.and_then(|identity| identity.epoch()),
                    rid = identity.and_then(|identity| identity.rid()),
                    request_generation =
                        identity.and_then(|identity| identity.request_generation()),
                    ready_generation = identity.and_then(|identity| identity.ready_generation()),
                    residency_id = identity.and_then(|identity| identity.residency_id()),
                    claim_id = claim.map(|id| id.claim_id.as_str()),
                    landing_id = claim.map(|id| id.landing_id.as_str()),
                    executor_id = claim.map(|id| id.executor_id.as_str()),
                    reservation_id = claim.map(|id| id.reservation_id),
                    preparation_landing_id = identity
                        .and_then(|identity| identity.preparation())
                        .map(|value| value.0),
                    preparation_target_id = identity
                        .and_then(|identity| identity.preparation())
                        .map(|value| value.1),
                    preparation_deadline_unix_ms = identity
                        .and_then(|identity| identity.preparation())
                        .map(|value| value.2),
                    job_id = message.trace.job_id,
                    endpoint_generation = message.trace.endpoint_generation,
                    ?result,
                    discarded = queued_backlog_sample,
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
    control_counters: Mutex<HashMap<String, Weak<AtomicUsize>>>,
    io_timeout: Duration,
    idle_timeout: Duration,
    port: u16,
    local_control_endpoint: String,
    next_endpoint_generation: AtomicU64,
    next_job_id: AtomicU64,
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
        Self::with_dispatch(host, port, io_timeout, idle_timeout, move |frames| {
            incoming.send(frames).is_ok()
        })
    }

    /// Demultiplex directly on the socket so a bounded consumer never builds
    /// an unbounded backlog in an intermediate channel.
    pub(crate) fn dispatch(
        host: &str,
        port: u16,
        receive: impl Fn(Vec<Bytes>) -> bool + Send + Sync + 'static,
    ) -> Result<Self, NetError> {
        Self::with_dispatch(host, port, IO_TIMEOUT, IDLE_TIMEOUT, receive)
    }

    fn with_dispatch(
        host: &str,
        port: u16,
        io_timeout: Duration,
        idle_timeout: Duration,
        receive: impl Fn(Vec<Bytes>) -> bool + Send + Sync + 'static,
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
        runtime.spawn(zmtp::serve_dispatch(
            listener,
            std::sync::Arc::new(receive),
            CONTROL_RECEIVE_LIMITS,
            io_timeout,
        ));
        Ok(Self {
            runtime,
            outgoing: Arc::new(Mutex::new(HashMap::new())),
            control_counters: Mutex::new(HashMap::new()),
            io_timeout,
            idle_timeout,
            port,
            local_control_endpoint: if host.contains(':') {
                format!("tcp://[{host}]:{port}")
            } else {
                format!("tcp://{host}:{port}")
            },
            next_endpoint_generation: AtomicU64::new(1),
            next_job_id: AtomicU64::new(1),
        })
    }

    /// The PULL socket's port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Include both queued messages and the current socket send. This is a
    /// local I/O fence; only a peer's positive protocol ACK proves reception.
    pub(crate) fn control_pending(&self, host: &str, port: u16) -> bool {
        let address = if host.contains(':') && !host.starts_with('[') {
            format!("tcp://[{host}]:{port}")
        } else {
            format!("tcp://{host}:{port}")
        };
        self.control_counters
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&address)
            .and_then(Weak::upgrade)
            .is_some_and(|counter| counter.load(Ordering::Acquire) != 0)
    }

    /// Queue a message without waiting for network I/O or queue capacity.
    pub fn send(&self, host: &str, port: u16, frames: Vec<Bytes>) -> Result<(), SendError> {
        self.enqueue(host, port, frames, false, None, None)
    }

    /// Queue authenticated control frames with their producer-owned identity.
    /// A successful return acknowledges enqueue only, not remote delivery.
    pub(crate) fn send_control(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
        identity: ControlMessageIdentity,
    ) -> Result<(), SendError> {
        self.enqueue(host, port, frames, false, Some(identity), None)
    }

    pub(crate) fn send_control_tracked(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
        identity: ControlMessageIdentity,
    ) -> Result<ControlSendTicket, SendError> {
        let (ticket, completion) = ControlSendTicket::pending();
        self.enqueue(host, port, frames, false, Some(identity), Some(completion))?;
        Ok(ticket)
    }

    /// Queue an idempotent notification at most once while an identical
    /// notification is queued or being sent. A later poll can retry it.
    pub fn send_coalesced(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
    ) -> Result<(), SendError> {
        self.enqueue(host, port, frames, true, None, None)
    }

    fn enqueue(
        &self,
        host: &str,
        port: u16,
        frames: Vec<Bytes>,
        coalesce: bool,
        identity: Option<ControlMessageIdentity>,
        completion: Option<ControlSendCompletion>,
    ) -> Result<(), SendError> {
        let address = if host.contains(':') && !host.starts_with('[') {
            format!("tcp://[{host}]:{port}")
        } else {
            format!("tcp://{host}:{port}")
        };
        let mut outgoing = self.outgoing.lock().unwrap_or_else(|e| e.into_inner());
        // Old endpoint generations may still be dropping jobs after their
        // channel closes. Share the real counter while any such owner lives.
        let control_jobs = {
            let mut counters = self
                .control_counters
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            counters.retain(|_, counter| counter.strong_count() != 0);
            if let Some(counter) = counters.get(&address).and_then(Weak::upgrade) {
                counter
            } else {
                let counter = Arc::new(AtomicUsize::new(0));
                counters.insert(address.clone(), Arc::downgrade(&counter));
                counter
            }
        };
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
                generation: next_diagnostic_id(&self.next_endpoint_generation),
                control_jobs,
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
        let trace = Arc::new(MessageTrace {
            endpoint: address.clone(),
            local_control_endpoint: self.local_control_endpoint.clone(),
            endpoint_generation: endpoint.generation,
            job_id: next_diagnostic_id(&self.next_job_id),
            wire_family: if crate::ready::is_control(&frames) {
                "decode_ready"
            } else {
                "other"
            },
            identity,
        });
        let message = Message {
            frames,
            pending,
            trace: trace.clone(),
            state: MessageState::Queued,
            _control_job: trace
                .identity
                .as_ref()
                .map(|_| ControlJob::new(&endpoint.control_jobs)),
            control_completion: completion,
        };
        match endpoint.outgoing.try_send(message) {
            Ok(()) => {
                // I/O can run before this producer logs; join events by owned IDs.
                trace.record("pd_net_enqueue", "queue", None, None);
                Ok(())
            }
            Err(error) => {
                let error = match error {
                    tokio::sync::mpsc::error::TrySendError::Full(mut message) => {
                        message.state = MessageState::Rejected;
                        SendError::Full(address)
                    }
                    tokio::sync::mpsc::error::TrySendError::Closed(mut message) => {
                        message.state = MessageState::Rejected;
                        SendError::Closed(address)
                    }
                };
                trace.record("pd_net_enqueue_rejected", "queue", None, None);
                tracing::warn!(%error, "could not queue a PD control message");
                Err(error)
            }
        }
    }
}

impl Drop for Sockets {
    fn drop(&mut self) {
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
    fn diagnostic_and_job_counters_reject_overflow_without_reuse() {
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_diagnostic_id(&counter), u64::MAX - 1);
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
        assert!(std::panic::catch_unwind(|| next_diagnostic_id(&counter)).is_err());
        assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);

        let pending = Arc::new(AtomicUsize::new(0));
        let job = ControlJob::new(&pending);
        assert_eq!(pending.load(Ordering::Acquire), 1);
        drop(job);
        assert_eq!(pending.load(Ordering::Acquire), 0);
        pending.store(usize::MAX, Ordering::Release);
        assert!(std::panic::catch_unwind(|| ControlJob::new(&pending)).is_err());
        assert_eq!(pending.load(Ordering::Acquire), usize::MAX);
    }

    #[test]
    fn control_job_counter_tracks_concurrent_guard_lifetimes() {
        let counter = Arc::new(AtomicUsize::new(0));
        let boundary = Arc::new(std::sync::Barrier::new(5));
        let threads = (0..4)
            .map(|_| {
                let counter = counter.clone();
                let boundary = boundary.clone();
                std::thread::spawn(move || {
                    let jobs = (0..16)
                        .map(|_| ControlJob::new(&counter))
                        .collect::<Vec<_>>();
                    boundary.wait();
                    boundary.wait();
                    drop(jobs);
                })
            })
            .collect::<Vec<_>>();
        boundary.wait();
        assert_eq!(counter.load(Ordering::Acquire), 64);
        boundary.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::Acquire), 0);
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
                Ok((stream, _)) => {
                    // Accepted sockets inherit O_NONBLOCK on some platforms.
                    // These raw peers use blocking I/O with explicit deadlines.
                    stream.set_nonblocking(false).unwrap();
                    return stream;
                }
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

    fn control_identity(sender: &Sockets, label: &str) -> ControlMessageIdentity {
        ControlMessageIdentity::new(
            crate::ready::ControlMessageKind::PeerClosing,
            crate::ready::ControlNodeIdentity {
                instance: "local".into(),
                host: "127.0.0.1".into(),
                port: sender.port(),
            },
            Some("peer".into()),
            ControlOperationIdentity::PeerLifecycle { challenge: None },
            label.as_bytes(),
        )
    }

    #[test]
    fn a_tracked_control_write_reports_its_actual_socket_completion() {
        let (incoming, received) = mpsc::channel();
        let peer = Sockets::start("127.0.0.1", incoming).unwrap();
        let (unused, _) = mpsc::channel();
        let sender = Sockets::start("127.0.0.1", unused).unwrap();
        let ticket = sender
            .send_control_tracked(
                "127.0.0.1",
                peer.port(),
                vec![ascii("closing")],
                control_identity(&sender, "closing"),
            )
            .unwrap();
        assert_eq!(
            received.recv_timeout(Duration::from_secs(2)).unwrap(),
            [ascii("closing")]
        );
        wait_until(|| ticket.try_result().is_some());
        assert_eq!(ticket.try_result(), Some(Ok(())));
        wait_until(|| !sender.control_pending("127.0.0.1", peer.port()));
    }

    #[test]
    fn failed_and_discarded_control_writes_never_become_successful_fences() {
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let (unused, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            unused,
            Duration::from_millis(300),
            IDLE_TIMEOUT,
        )
        .unwrap();
        let first = sender
            .send_control_tracked(
                "127.0.0.1",
                port,
                vec![ascii("first")],
                control_identity(&sender, "first"),
            )
            .unwrap();
        let _held = accept_with_deadline(&stalled);
        let second = sender
            .send_control_tracked(
                "127.0.0.1",
                port,
                vec![ascii("queued")],
                control_identity(&sender, "queued"),
            )
            .unwrap();
        assert!(
            sender.control_pending("127.0.0.1", port),
            "the current socket handshake is a real owner"
        );
        assert!(first.try_result().is_none());
        wait_until(|| first.try_result().is_some() && second.try_result().is_some());
        assert!(matches!(first.try_result(), Some(Err(_))));
        assert!(matches!(second.try_result(), Some(Err(_))));
        wait_until(|| !sender.control_pending("127.0.0.1", port));
    }

    #[test]
    fn replacing_an_endpoint_does_not_hide_an_old_control_write_owner() {
        let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = stalled.local_addr().unwrap().port();
        let address = format!("tcp://127.0.0.1:{port}");
        let (unused, _) = mpsc::channel();
        let sender = Sockets::with_timeouts(
            "127.0.0.1",
            0,
            unused,
            Duration::from_millis(300),
            IDLE_TIMEOUT,
        )
        .unwrap();
        let (ticket, completion) = ControlSendTicket::pending();
        sender
            .enqueue(
                "127.0.0.1",
                port,
                vec![ascii("old")],
                true,
                Some(control_identity(&sender, "old")),
                Some(completion),
            )
            .unwrap();
        let _held = accept_with_deadline(&stalled);
        let old = sender.outgoing.lock().unwrap()[&address].pending.clone();
        // The existing coalescing guard holds the actual old Message's Drop,
        // creating the closed-channel/replacement window deterministically.
        let hold = old.lock().unwrap();
        wait_until(|| {
            sender.outgoing.lock().unwrap()[&address]
                .outgoing
                .is_closed()
        });
        sender
            .send("127.0.0.1", port, vec![ascii("new non-control message")])
            .unwrap();
        assert!(matches!(ticket.try_result(), Some(Err(_))));
        assert!(
            sender.control_pending("127.0.0.1", port),
            "a new generation cannot hide the old generation's still-owned message"
        );
        drop(hold);
        drop(old);
        wait_until(|| !sender.control_pending("127.0.0.1", port));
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

    #[derive(Clone, Default)]
    struct DiagnosticCapture {
        events: Arc<Mutex<Vec<HashMap<String, String>>>>,
        span_id: Arc<std::sync::atomic::AtomicU64>,
    }

    struct DiagnosticFields(HashMap<String, String>);

    impl tracing::field::Visit for DiagnosticFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().into(), format!("{value:?}"));
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.0.insert(field.name().into(), value.into());
        }
    }

    impl tracing::Subscriber for DiagnosticCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "ts_pd::net"
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(
                self.span_id
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1,
            )
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = DiagnosticFields(HashMap::new());
            event.record(&mut fields);
            self.events.lock().unwrap().push(fields.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    impl DiagnosticCapture {
        fn records(&self, event: &str, endpoint: &str) -> Vec<HashMap<String, String>> {
            self.events
                .lock()
                .unwrap()
                .iter()
                .filter(|row| {
                    row.get("event").is_some_and(|value| value == event)
                        && row.get("endpoint").is_some_and(|value| value == endpoint)
                })
                .cloned()
                .collect()
        }
    }

    fn with_diagnostics(test_name: &str, run: impl FnOnce(DiagnosticCapture)) {
        const CHILD: &str = "TS_PD_NET_DIAGNOSTIC_CHILD";
        if std::env::var(CHILD).ok().as_deref() != Some(test_name) {
            let exact = format!(
                "{}::{test_name}",
                module_path!().split_once("::").unwrap().1
            );
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &exact, "--nocapture"])
                .env(CHILD, test_name)
                .status()
                .unwrap();
            assert!(
                status.success(),
                "isolated native PD diagnostic behavior failed: {test_name}"
            );
            return;
        }
        let capture = DiagnosticCapture::default();
        // Sockets owns its own Tokio runtime; use a process-wide subscriber in
        // an isolated child so the actual worker task's events are observed.
        tracing::subscriber::set_global_default(capture.clone()).unwrap();
        run(capture);
    }

    fn one_failure(capture: &DiagnosticCapture, address: &str) -> HashMap<String, String> {
        let failures = capture.records("pd_net_send_failed", address);
        assert_eq!(
            failures.len(),
            1,
            "one failed I/O must identify its current message separately from the FIFO backlog"
        );
        failures.into_iter().next().unwrap()
    }

    #[test]
    fn connection_failure_reports_current_message_when_backlog_is_zero() {
        with_diagnostics(
            "connection_failure_reports_current_message_when_backlog_is_zero",
            |capture| {
                let stalled = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                let port = stalled.local_addr().unwrap().port();
                let address = format!("tcp://127.0.0.1:{port}");
                let (incoming, _) = mpsc::channel();
                let sender = Sockets::with_timeouts(
                    "127.0.0.1",
                    0,
                    incoming,
                    Duration::from_millis(200),
                    IDLE_TIMEOUT,
                )
                .unwrap();
                sender
                    .send("127.0.0.1", port, vec![ascii("private-current-payload")])
                    .unwrap();
                let _held = accept_with_deadline(&stalled);
                wait_until(|| !sender.outgoing.lock().unwrap().contains_key(&address));
                let failure = one_failure(&capture, &address);
                assert_eq!(failure["phase"], "connect");
                assert_eq!(failure["failed_current"], "1");
                assert_eq!(failure["queued_backlog_sample"], "0");
                let queued = capture.records("pd_net_enqueue", &address);
                assert_eq!(queued.len(), 1);
                assert_eq!(failure["job_id"], queued[0]["job_id"]);
                assert_eq!(
                    failure["endpoint_generation"],
                    queued[0]["endpoint_generation"]
                );
                assert!(capture.records("pd_net_discarded", &address).is_empty());
                assert!(!format!("{:?}", capture.events.lock().unwrap())
                    .contains("private-current-payload"));
            },
        );
    }

    #[test]
    fn failure_accounts_for_current_and_each_discarded_queued_message() {
        with_diagnostics(
            "failure_accounts_for_current_and_each_discarded_queued_message",
            |capture| {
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
                    .send_coalesced("127.0.0.1", port, vec![ascii("current")])
                    .unwrap();
                let _held = accept_with_deadline(&stalled);
                let retired = Arc::downgrade(&sender.outgoing.lock().unwrap()[&address].pending);
                for value in 0..3 {
                    sender
                        .send_coalesced("127.0.0.1", port, vec![ascii("backlog"), ascii(value)])
                        .unwrap();
                }
                wait_until(|| {
                    !sender.outgoing.lock().unwrap().contains_key(&address)
                        && retired.upgrade().is_none()
                });
                let failure = one_failure(&capture, &address);
                assert_eq!(failure["failed_current"], "1");
                assert_eq!(failure["queued_backlog_sample"], "3");
                let queued = capture.records("pd_net_enqueue", &address);
                assert_eq!(queued.len(), 4);
                assert_eq!(failure["job_id"], queued[0]["job_id"]);
                let discarded = capture.records("pd_net_discarded", &address);
                assert_eq!(discarded.len(), 3);
                let expected: HashSet<_> = queued
                    .iter()
                    .skip(1)
                    .map(|row| row["job_id"].clone())
                    .collect();
                let actual: HashSet<_> =
                    discarded.iter().map(|row| row["job_id"].clone()).collect();
                assert_eq!(actual, expected);
                assert!(!actual.contains(&failure["job_id"]));
                assert!(discarded
                    .iter()
                    .all(|row| row["endpoint_generation"] == failure["endpoint_generation"]));
            },
        );
    }

    #[test]
    fn sending_after_peer_exit_reports_current_job_and_keeps_other_peer_live() {
        with_diagnostics(
            "sending_after_peer_exit_reports_current_job_and_keeps_other_peer_live",
            |capture| {
                let (incoming, received) = mpsc::channel();
                let peer = Sockets::start("127.0.0.1", incoming).unwrap();
                let port = peer.port();
                let address = format!("tcp://127.0.0.1:{port}");
                let (incoming, _) = mpsc::channel();
                let sender = Sockets::with_timeouts(
                    "127.0.0.1",
                    0,
                    incoming,
                    Duration::from_millis(100),
                    IDLE_TIMEOUT,
                )
                .unwrap();
                sender
                    .send("127.0.0.1", port, vec![ascii("warmup")])
                    .unwrap();
                assert_eq!(
                    received.recv_timeout(Duration::from_secs(2)).unwrap(),
                    vec![ascii("warmup")]
                );
                let (incoming, delivered) = mpsc::channel();
                let healthy = Sockets::start("127.0.0.1", incoming).unwrap();
                // The peer really completed ZMQ's handshake and received a message
                // before its runtime/listener are closed.
                drop(peer);
                let mut failed = false;
                for attempt in 0..6 {
                    sender
                        .send("127.0.0.1", port, vec![ascii("after-exit"), ascii(attempt)])
                        .unwrap();
                    let queued = capture.records("pd_net_enqueue", &address);
                    let job = queued.last().expect(
                        "diagnostics missing: an accepted PD message has no enqueue identity",
                    )["job_id"]
                        .clone();
                    // Only one post-exit job may be outstanding. A scheduler delay
                    // must not create a backlog or silently replace this endpoint.
                    let outcome_deadline = std::time::Instant::now() + Duration::from_secs(3);
                    while !["pd_net_local_send_ok", "pd_net_send_failed"]
                        .iter()
                        .any(|event| {
                            capture
                                .records(event, &address)
                                .iter()
                                .any(|row| row["job_id"] == job)
                        })
                    {
                        assert!(
                            std::time::Instant::now() < outcome_deadline,
                            "diagnostics missing: accepted PD job {job} has no local send outcome"
                        );
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    if capture
                        .records("pd_net_send_failed", &address)
                        .iter()
                        .any(|row| row["job_id"] == job)
                    {
                        failed = true;
                        break;
                    }
                }
                assert!(
                    failed,
                    "closed peer did not produce a bounded actual send failure"
                );
                wait_until(|| !sender.outgoing.lock().unwrap().contains_key(&address));
                sender
                    .send("127.0.0.1", healthy.port(), vec![ascii("healthy")])
                    .unwrap();
                assert_eq!(
                    delivered.recv_timeout(Duration::from_secs(1)).unwrap(),
                    vec![ascii("healthy")]
                );
                let failure = one_failure(&capture, &address);
                assert_eq!(failure["phase"], "send");
                assert_eq!(failure["failed_current"], "1");
                assert_eq!(failure["queued_backlog_sample"], "0");
                let queued = capture.records("pd_net_enqueue", &address);
                assert!(queued.len() >= 2);
                assert!(queued.iter().any(|row| row["job_id"] == failure["job_id"]));
                let sent = capture.records("pd_net_local_send_ok", &address);
                assert!(sent.iter().any(|row| row["job_id"] == queued[0]["job_id"]));
                assert!(!sent.iter().any(|row| row["job_id"] == failure["job_id"]));
                assert!(capture.records("pd_net_discarded", &address).is_empty());
            },
        );
    }

    #[test]
    fn preparation_identity_is_preserved_in_enqueue_and_local_send_diagnostics() {
        with_diagnostics(
            "preparation_identity_is_preserved_in_enqueue_and_local_send_diagnostics",
            |capture| {
                let (incoming, received) = mpsc::channel();
                let receiver = Sockets::start("127.0.0.1", incoming).unwrap();
                let (unused, _) = mpsc::channel();
                let sender = Sockets::start("127.0.0.1", unused).unwrap();
                let address = format!("tcp://127.0.0.1:{}", receiver.port());
                let payload = b"private-preparation-payload";
                let frames = vec![
                    ascii("DecodeReady/1"),
                    ascii("private-test-tag"),
                    Bytes::copy_from_slice(payload),
                ];
                let identity = ControlMessageIdentity::new(
                    crate::ready::ControlMessageKind::PreparationRevoke,
                    crate::ready::ControlNodeIdentity {
                        instance: "wire-sender".into(),
                        host: "127.0.0.1".into(),
                        port: sender.port(),
                    },
                    Some("wire-recipient".into()),
                    ControlOperationIdentity::Preparation {
                        epoch: 41,
                        rid: "preparation-request".into(),
                        request_generation: 43,
                        residency_id: 47,
                        ready_generation: 53,
                        landing_id: "landing-resource-incarnation".into(),
                        target_id: "target-resource-incarnation".into(),
                        deadline_unix_ms: 123456789,
                    },
                    payload,
                );
                sender
                    .send_control("127.0.0.1", receiver.port(), frames.clone(), identity)
                    .unwrap();
                assert_eq!(
                    received.recv_timeout(Duration::from_secs(2)).unwrap(),
                    frames
                );
                // Receipt can precede either diagnostic; both must become observable.
                wait_until(|| {
                    ["pd_net_enqueue", "pd_net_local_send_ok"]
                        .iter()
                        .all(|event| capture.records(event, &address).len() == 1)
                });
                let queued = capture.records("pd_net_enqueue", &address);
                for event in ["pd_net_enqueue", "pd_net_local_send_ok"] {
                    let records = capture.records(event, &address);
                    assert_eq!(records.len(), 1);
                    let row = &records[0];
                    assert_eq!(row["job_id"], queued[0]["job_id"]);
                    assert_eq!(row["endpoint_generation"], queued[0]["endpoint_generation"]);
                    for (key, expected) in [
                        ("message_kind", "PreparationRevoke"),
                        ("operation_kind", "Preparation"),
                        ("sender_instance", "wire-sender"),
                        ("recipient_instance", "wire-recipient"),
                        ("query_epoch", "41"),
                        ("rid", "preparation-request"),
                        ("request_generation", "43"),
                        ("residency_id", "47"),
                        ("ready_generation", "53"),
                        ("preparation_landing_id", "landing-resource-incarnation"),
                        ("preparation_target_id", "target-resource-incarnation"),
                        ("preparation_deadline_unix_ms", "123456789"),
                    ] {
                        assert_eq!(row.get(key).map(String::as_str), Some(expected),
                        "actual {event} lost independently supplied preparation identity field {key}");
                    }
                }
                let logged = format!("{:?}", capture.events.lock().unwrap());
                assert!(!logged.contains("private-preparation-payload"));
                assert!(!logged.contains("private-test-tag"));
            },
        );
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
