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

//! The feed to the node's metrics relay (`metrics/relay.py`), which runs the
//! output plugins outside the rank process (RFC 0002, "Metrics").
//!
//! Producers never block: events queue in the PUSH socket, whose I/O thread
//! connects, reconnects and writes, and a full queue drops the event and
//! counts the drop, as `MetricEventSink.emit` promises its callers.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use omq_tokio::{blocking, Context, Message, Options, SocketType, TrySendError};

use crate::MetricsError;

/// Events waiting for the relay before new ones are dropped.
const QUEUE_CAPACITY: u32 = 16 * 1024;

/// How long dropping the sender waits for the relay to take queued events.
const CLOSE_LINGER: Duration = Duration::from_secs(1);

/// One metric update, as `MetricEvent` carries it.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricEvent {
    /// Wall-clock time of the update.
    pub timestamp_ns: u64,
    /// The metric's event name (a counter's ends in `_total`).
    pub metric: String,
    /// `inc`, `set` or `observe`.
    pub operation: &'static str,
    /// A counter's delta, a gauge's value or an observation.
    pub value: f64,
    /// Label names and values.
    pub labels: Vec<(String, String)>,
    /// Samples the observation stands for.
    pub weight: i64,
}

impl MetricEvent {
    /// The relay's message: a msgpack array of the fields in order, the
    /// labels as a map.
    pub fn encode(&self) -> Vec<u8> {
        let mut encoder = ts_wire::msgpack::Encoder::new();
        encoder.array_len(6);
        encoder.uint(self.timestamp_ns);
        encoder.str(&self.metric);
        encoder.str(self.operation);
        encoder.float(self.value);
        encoder.map_len(self.labels.len());
        for (name, value) in &self.labels {
            encoder.str(name);
            encoder.str(value);
        }
        encoder.int(self.weight);
        encoder.into_single_frame()
    }
}

/// The connection to the relay.
#[derive(Debug)]
pub(crate) struct RelaySender {
    /// `Some` until dropped.
    socket: Option<blocking::Socket>,
    dropped: AtomicU64,
}

impl RelaySender {
    /// Connect to the relay bound at `endpoint`. The socket reconnects on its
    /// own; events queue while the relay is away.
    pub(crate) fn connect(endpoint: &str) -> Result<Self, MetricsError> {
        let socket = Context::with_name("ts-metrics").blocking_socket(
            SocketType::Push,
            Options::default().send_hwm(QUEUE_CAPACITY),
        );
        socket.connect(endpoint)?;
        Ok(Self {
            socket: Some(socket),
            dropped: AtomicU64::new(0),
        })
    }

    pub(crate) fn emit(&self, event: &MetricEvent) {
        let Some(socket) = &self.socket else {
            return;
        };
        match socket.try_send(Message::single(event.encode())) {
            Ok(()) | Err(TrySendError::Closed) => {}
            Err(TrySendError::Error(error)) => {
                tracing::warn!(%error, "metrics relay send failed; dropping an event");
            }
            Err(TrySendError::Full(_)) => {
                let dropped = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
                if dropped.is_power_of_two() {
                    tracing::warn!(dropped, "metrics relay queue full; dropping events");
                }
            }
        }
    }

    /// Events dropped on a full queue so far.
    pub(crate) fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

impl Drop for RelaySender {
    fn drop(&mut self) {
        if let Some(socket) = self.socket.take() {
            if let Err(error) = socket.close_with_linger(Some(CLOSE_LINGER)) {
                tracing::warn!(%error, "closing the metrics relay socket failed");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(value: f64) -> MetricEvent {
        MetricEvent {
            timestamp_ns: 1,
            metric: "tokenspeed:test_total".to_owned(),
            operation: "inc",
            value,
            labels: Vec::new(),
            weight: 1,
        }
    }

    #[test]
    fn events_reach_a_relay_that_binds_after_the_sender_connects() {
        let path =
            std::env::temp_dir().join(format!("ts-metrics-relay-{}.sock", std::process::id()));
        let endpoint = format!("ipc://{}", path.display());
        let sender = RelaySender::connect(&endpoint).unwrap();
        sender.emit(&event(1.0));
        let relay = Context::new().blocking_socket(SocketType::Pull, Options::default());
        relay.bind(endpoint.as_str()).unwrap();
        sender.emit(&event(2.0));
        for value in [1.0, 2.0] {
            let message = relay.recv_timeout(Duration::from_secs(5)).unwrap();
            let frames: Vec<Vec<u8>> = message.iter().map(|frame| frame.to_vec()).collect();
            assert_eq!(frames, [event(value).encode()]);
        }
        assert_eq!(sender.dropped(), 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn dropping_the_sender_after_a_burst_delivers_it() {
        const EVENTS: u32 = 10_000;
        let relay = Context::new().blocking_socket(
            SocketType::Pull,
            Options::default().recv_hwm(2 * QUEUE_CAPACITY),
        );
        let endpoint = relay.bind("tcp://127.0.0.1:0").unwrap().to_string();
        let sender = RelaySender::connect(&endpoint).unwrap();
        for value in 0..EVENTS {
            sender.emit(&event(f64::from(value)));
        }
        assert_eq!(sender.dropped(), 0);
        drop(sender);
        for value in 0..EVENTS {
            let message = relay.recv_timeout(Duration::from_secs(5)).unwrap();
            let frames: Vec<Vec<u8>> = message.iter().map(|frame| frame.to_vec()).collect();
            assert_eq!(frames, [event(f64::from(value)).encode()]);
        }
    }

    #[test]
    fn a_full_queue_drops_and_counts_events() {
        let unbound = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("tcp://{}", unbound.local_addr().unwrap());
        drop(unbound);
        let sender = RelaySender::connect(&endpoint).unwrap();
        for _ in 0..2 * QUEUE_CAPACITY {
            sender.emit(&event(1.0));
        }
        assert!(sender.dropped() > 0);
    }
}
