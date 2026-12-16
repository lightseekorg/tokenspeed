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

//! Client errors.

use std::time::Duration;

/// An error from connecting to the engines or submitting a request.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A socket operation failed.
    #[error("zmq: {0}")]
    Zmq(#[from] zeromq::ZmqError),
    /// A message did not match the wire schema.
    #[error("wire: {0}")]
    Wire(#[from] ts_wire::Error),
    /// Not every engine finished a handshake stage in time.
    #[error("handshake timed out after {timeout:?} waiting for {stage} from engines {pending:?}")]
    HandshakeTimeout {
        /// The stage that did not complete.
        stage: &'static str,
        /// Engine indices that had not completed it.
        pending: Vec<u16>,
        /// The configured handshake timeout.
        timeout: Duration,
    },
    /// An engine broke the handshake protocol.
    #[error("handshake: {0}")]
    Handshake(String),
    /// The request cannot be submitted as given.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// Delivery may have committed; never requeue this request on another worker.
    #[error("native admission outcome for `{rid}` is unknown: {reason}")]
    AdmissionUncertain {
        /// Original identity to cancel at the selected engine.
        rid: String,
        /// Lost or invalid authoritative acknowledgement.
        reason: String,
    },
    /// A request with this id is already in flight.
    #[error("request id `{0}` is already in flight")]
    DuplicateRequestId(String),
    /// The engine did not accept the message in time.
    #[error("sending to engine {engine_index} timed out after {timeout:?}")]
    SendTimeout {
        /// The engine the message was for.
        engine_index: u16,
        /// The configured send timeout.
        timeout: Duration,
    },
    /// The native owner did not retire within the explicit wait budget.
    #[error("request `{rid}` on engine {engine_index} is still retiring after {timeout:?} (nonce {retirement_nonce})")]
    RetirementTimeout {
        /// External request ID whose native retirement remains unconfirmed.
        rid: String,
        /// Native engine selected for this request attempt.
        engine_index: u16,
        /// Immutable nonce of the pending request attempt.
        retirement_nonce: String,
        /// Explicit caller budget used while waiting for the receipt.
        timeout: Duration,
    },
    /// A control request expired before acquiring its operation turn; it was not sent.
    #[error("control {operation} timed out in its queue after {timeout:?}")]
    ControlQueueTimeout {
        /// The expected control reply kind.
        operation: &'static str,
        /// The caller's total operation budget.
        timeout: Duration,
    },
    /// The engines are gone; see [`StreamError`] for why.
    #[error("engines unavailable: {0}")]
    Unavailable(StreamError),
}

/// Why a request's output stream ended without a finished output.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum StreamError {
    /// The consumer failed to drain a bounded Decode Ready stream.
    #[error("Decode Ready result consumer exceeded the pending token limit")]
    ReadyOutputBackpressure,
    /// A Ready engine group cannot deliver results over its output route.
    #[error("Decode Ready engine {engine_index} output route failed: {cause:?}")]
    ReadyOutputRoute {
        /// Engine reporting the terminal route failure.
        engine_index: u16,
        /// Queue overload or a disconnected output socket.
        cause: ts_wire::frames::ReadyOutputFailure,
    },
    /// The claimed source or executor terminated the handoff.
    #[error("Decode Ready handoff failed")]
    ReadyHandoffFailed,
    /// A matching executor skipped or overlapped the frontend token boundary.
    #[error("Decode Ready output sequence does not follow the acknowledged prefix")]
    ReadyOutputSequence,
    /// An engine output could not be decoded; pending replies cannot be trusted.
    #[error("invalid engine output: {0}")]
    Protocol(String),
    /// This client explicitly cancelled the stream. Engine resource
    /// retirement may still be in progress.
    #[error("the request was cancelled by this client")]
    Cancelled,
    /// An engine announced its shutdown. On this wire the announcement does
    /// not say which engine, and an engine group cannot serve with a rank
    /// missing, so every stream ends.
    #[error("an engine shut down")]
    EngineDead,
    /// The output socket failed.
    #[error("output socket failed: {0}")]
    Transport(String),
    /// Native admission refused before installing this optional retirement owner.
    #[error("native retirement admission refused: {0}")]
    RetirementRefused(String),
    /// A dispatched control operation did not finish within its total budget.
    #[error("control {operation} timed out after {timeout:?}")]
    ControlTimeout {
        /// The expected control reply kind.
        operation: &'static str,
        /// The caller's total operation budget.
        timeout: Duration,
    },
    /// The client was dropped.
    #[error("the client was dropped")]
    ClientClosed,
}

/// Result alias for client operations.
pub type Result<T> = std::result::Result<T, Error>;
