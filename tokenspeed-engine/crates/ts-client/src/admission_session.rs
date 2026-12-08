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

//! Bounded, cancellation-safe admission-session control exchanges.

use crate::{EngineInfo, Error, Result, StreamError};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use tokio::sync::oneshot;
use ts_wire::{
    AdmissionSealReply, AdmissionSealRequest, EngineCoreReadyResponse, RequestAdmissionSession,
    RequestNotSubmitted,
};

/// Native decision about one permanently closed admission session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionSessionSeal {
    /// Every registered replica certified that no admission was installed.
    NotSubmitted(RequestNotSubmitted),
    /// An actual admission occurred; every owner still needs its ordinary retirement certificate.
    Admitted(u64),
}

#[derive(Default)]
pub(crate) struct Registry {
    state: Mutex<State>,
}
#[derive(Default)]
struct State {
    capacity: Option<usize>,
    pending: BTreeMap<String, Waiter>,
    closed: Option<StreamError>,
}
struct Waiter {
    engine: EngineInfo,
    session: RequestAdmissionSession,
    done: oneshot::Sender<Result<AdmissionSessionSeal>>,
}
/// Owns exactly one registration until its reply, cancellation, or send failure.
pub(crate) struct Pending {
    registry: Arc<Registry>,
    pub(crate) request: AdmissionSealRequest,
    receiver: Option<oneshot::Receiver<Result<AdmissionSessionSeal>>>,
}
fn lock<T>(value: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
pub(crate) fn compatible(ready: &EngineCoreReadyResponse) -> bool {
    crate::retirement::compatible(ready)
        && (ready.takes_ready_requests() || ready.takes("request_admission_session_add_v1"))
        && ready.takes("request_admission_seal_v1")
        && [
            ("RequestAdmissionSession", RequestAdmissionSession::FIELDS),
            ("RequestNotSubmitted", RequestNotSubmitted::FIELDS),
            ("AdmissionSealRequest", AdmissionSealRequest::FIELDS),
            ("AdmissionSealReply", AdmissionSealReply::FIELDS),
        ]
        .into_iter()
        .all(|(name, expected)| {
            ready.positional_layouts.get(name).is_some_and(|actual| {
                actual
                    .iter()
                    .map(String::as_str)
                    .eq(expected.iter().copied())
            })
        })
}
pub(crate) fn add_compatible(ready: &EngineCoreReadyResponse) -> bool {
    compatible(ready)
        && ready.takes("request_admission_session_add_v1")
        && ready
            .positional_layouts
            .get("TokenizedGenerateReqInput")
            .is_some_and(|layout| {
                layout
                    .iter()
                    .map(String::as_str)
                    .eq(ts_wire::TokenizedGenerateReqInput::FIELDS.iter().copied())
            })
}

impl Registry {
    pub(crate) fn enable(&self, capacity: usize) -> Result<()> {
        let mut state = lock(&self.state);
        if capacity == 0 || state.capacity.is_some_and(|old| old != capacity) {
            return Err(Error::InvalidRequest(
                "admission seal capacity must be positive and immutable".into(),
            ));
        }
        state.capacity = Some(capacity);
        Ok(())
    }
    pub(crate) fn register(
        self: &Arc<Self>,
        engine: &EngineInfo,
        session: RequestAdmissionSession,
    ) -> Result<Pending> {
        if !session.is_valid() || !compatible(&engine.ready) {
            return Err(Error::InvalidRequest(
                "admission seal requires a valid session and compatible native engine".into(),
            ));
        }
        let mut state = lock(&self.state);
        if let Some(reason) = &state.closed {
            return Err(Error::Unavailable(reason.clone()));
        }
        let capacity = state.capacity.ok_or_else(|| {
            Error::InvalidRequest("admission seal registry is not enabled".into())
        })?;
        if state.pending.len() >= capacity {
            return Err(Error::InvalidRequest(
                "admission seal capacity exhausted".into(),
            ));
        }
        let seal_id = uuid::Uuid::new_v4().to_string();
        let (done, receiver) = oneshot::channel();
        state.pending.insert(
            seal_id.clone(),
            Waiter {
                engine: engine.clone(),
                session: session.clone(),
                done,
            },
        );
        Ok(Pending {
            registry: self.clone(),
            request: AdmissionSealRequest { seal_id, session },
            receiver: Some(receiver),
        })
    }
    pub(crate) fn receive(&self, reply: AdmissionSealReply) -> Result<()> {
        if !reply.is_valid() {
            return Err(Error::InvalidRequest(
                "invalid native admission seal reply".into(),
            ));
        }
        let mut state = lock(&self.state);
        // A cancelled exchange may arrive late. Its UUID cannot complete another waiter.
        let Some(waiter) = state.pending.get(&reply.seal_id) else {
            return Ok(());
        };
        if waiter.session != reply.session
            || waiter.engine.index != reply.producer_engine_index
            || reply.not_submitted.as_ref().is_some_and(|proof| {
                proof.observer_id != waiter.engine.ready.retirement_instance_id
                    || proof.replica_ranks != waiter.engine.ready.retirement_ranks
            })
        {
            return Err(Error::InvalidRequest(
                "native admission seal changed its registered identity or replica scope".into(),
            ));
        }
        let result = match (reply.not_submitted, reply.native_admission_id, reply.error) {
            (Some(proof), None, None) => Ok(AdmissionSessionSeal::NotSubmitted(proof)),
            (None, Some(admission), None) => Ok(AdmissionSessionSeal::Admitted(admission)),
            (None, None, Some(error)) => Err(Error::InvalidRequest(error)),
            _ => unreachable!("validated exclusive result"),
        };
        let waiter = state.pending.remove(&reply.seal_id).expect("present above");
        let _ = waiter.done.send(result);
        Ok(())
    }
    pub(crate) fn close(&self, reason: StreamError) {
        let mut state = lock(&self.state);
        if state.closed.is_none() {
            state.closed = Some(reason.clone());
        }
        for (_, waiter) in std::mem::take(&mut state.pending) {
            let _ = waiter.done.send(Err(Error::Unavailable(reason.clone())));
        }
    }
}
impl Pending {
    pub(crate) async fn wait(mut self) -> Result<AdmissionSessionSeal> {
        self.receiver
            .take()
            .expect("one receiver")
            .await
            .map_err(|_| Error::Unavailable(StreamError::ClientClosed))?
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        lock(&self.registry.state)
            .pending
            .remove(&self.request.seal_id);
    }
}
