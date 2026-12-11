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

//! Decode admissions waiting for all prefill embedding receivers. Every rank
//! retains the admission and room lease. Only the replica owner performs I/O.
use crate::{event_loop::RoomLease, ingress::Admission};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    time::{Duration, Instant},
};
use ts_pd::readiness::{Decision, Queries, Ticket};

const MAX_METADATA_BYTES: usize = 64 << 20;
pub(crate) const PER_ROUND: usize = 32;

pub(crate) struct Pending {
    pub admission: Box<Admission>,
    pub lease: Option<RoomLease>,
    deadline: Instant,
    bytes: usize,
    _ticket: Option<Ticket>,
    ready: bool,
}

pub(crate) struct Gate {
    limit: usize,
    timeout: Duration,
    next: u64,
    bytes: usize,
    pending: BTreeMap<u64, Pending>,
    rids: HashMap<String, u64>,
    ready: VecDeque<u64>,
    refused: Vec<Decision>,
    queries: Option<Queries>,
}

impl Gate {
    pub fn new(limit: usize, timeout: Duration, owner: bool) -> Self {
        Self {
            limit,
            timeout,
            next: 0,
            bytes: 0,
            pending: BTreeMap::new(),
            rids: HashMap::new(),
            ready: VecDeque::new(),
            refused: Vec::new(),
            queries: owner.then(|| Queries::start(limit).expect("starting EPD query worker")),
        }
    }
    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }
    pub fn contains(&self, rid: &str) -> bool {
        self.rids.contains_key(rid)
    }
    pub fn has_capacity(&self, bytes: usize) -> bool {
        self.pending.len() < self.limit && bytes <= MAX_METADATA_BYTES - self.bytes
    }
    pub fn stage(&mut self, admission: Box<Admission>, lease: Option<RoomLease>, bytes: usize) {
        let id = self.next;
        self.next = self.next.checked_add(1).expect("EPD attempt id overflow");
        let b = admission
            .bootstrap
            .as_ref()
            .expect("EPD request carries a PD room");
        let deadline = Instant::now() + self.timeout;
        let ticket = self
            .queries
            .as_ref()
            .and_then(|queries| queries.watch(id, b.clone(), deadline));
        if self.queries.is_some() && ticket.is_none() {
            self.refused.push((
                id,
                b.room,
                Err("EPD readiness query capacity exhausted".into()),
            ));
        }
        tracing::debug!(
            rid = admission.rid,
            room = b.room,
            attempt = id,
            bytes,
            "EPD decode staged"
        );
        self.bytes += bytes;
        self.rids.insert(admission.rid.clone(), id);
        self.pending.insert(
            id,
            Pending {
                admission,
                lease,
                deadline,
                bytes,
                _ticket: ticket,
                ready: false,
            },
        );
    }
    pub fn decisions(&mut self) -> Vec<Decision> {
        let now = Instant::now();
        let mut result = std::mem::take(&mut self.refused);
        // IDs increase with the common waiting budget. Only the expired prefix
        // is visited, even if every request is waiting on a different P.
        result.extend(
            self.pending
                .iter()
                .take(PER_ROUND)
                .take_while(|(_, p)| p.deadline <= now)
                .map(|(id, p)| {
                    (
                        *id,
                        p.admission.bootstrap.as_ref().unwrap().room,
                        Err("EPD embedding readiness timed out".into()),
                    )
                }),
        );
        if let Some(queries) = &self.queries {
            result.extend(queries.decisions());
        }
        result
    }
    pub fn decide(&mut self, (id, room, status): Decision) -> Option<(Pending, String)> {
        let p = self.pending.get_mut(&id)?;
        if p.admission.bootstrap.as_ref()?.room != room {
            return None;
        }
        match status {
            Ok(version) => {
                if !p.ready {
                    if let Some(lease) = &mut p.lease {
                        lease.prefill_route = Some(version);
                    }
                    p.ready = true;
                    tracing::debug!(
                        rid = p.admission.rid,
                        room,
                        attempt = id,
                        "EPD decode ready"
                    );
                    self.ready.push_back(id);
                }
                None
            }
            Err(reason) => {
                if p.ready {
                    self.ready.retain(|&queued| queued != id);
                }
                self.remove(id).map(|p| (p, reason))
            }
        }
    }
    pub fn pop_ready(&mut self) -> Option<Pending> {
        while let Some(id) = self.ready.pop_front() {
            if let Some(p) = self.remove(id) {
                return Some(p);
            }
        }
        None
    }
    fn remove(&mut self, id: u64) -> Option<Pending> {
        let p = self.pending.remove(&id)?;
        self.rids.remove(&p.admission.rid);
        self.bytes -= p.bytes;
        Some(p)
    }
    pub fn cancel(&mut self, rid: &str) -> Option<Pending> {
        let id = *self.rids.get(rid)?;
        self.ready.retain(|&queued| queued != id);
        self.remove(id)
    }
    pub fn drain(&mut self) -> impl Iterator<Item = Pending> {
        self.rids.clear();
        self.ready.clear();
        self.bytes = 0;
        std::mem::take(&mut self.pending).into_values()
    }
}
