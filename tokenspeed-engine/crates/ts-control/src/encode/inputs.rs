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

//! One admission budget per encoder. Only the control thread reserves space.
//! A forward thread may return space while a TP exchange is in progress.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use bytes::Bytes;
use ts_wire::EncodeRequest;

use crate::image_shm::EncoderSegment;

/// A count and a byte budget for pending encoder inputs on a TP rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputLimits {
    /// Number of media items.
    pub items: usize,
    /// Serialized inputs plus the tensor bytes in shared memory.
    pub bytes: u64,
}

impl Default for InputLimits {
    fn default() -> Self {
        Self {
            items: 1024,
            bytes: 16 << 30,
        }
    }
}

impl InputLimits {
    /// Advertise only capacity every rank can honor. Do this before the
    /// frontend handshake, when no forward can hold input space yet.
    pub fn common(
        self,
        mesh: &mut ts_collective::Mesh,
        group: &ts_collective::Group,
    ) -> Result<Self, ts_collective::Error> {
        if group.size() == 1 {
            return Ok(self);
        }
        let mut common = self;
        // The budgets are unsigned, including a potentially large byte limit.
        for pair in mesh.all_gather_i64(group, &[self.items as i64, self.bytes as i64])? {
            common.intersect(Self {
                items: pair[0] as usize,
                bytes: pair[1] as u64,
            });
        }
        Ok(common)
    }

    pub(super) fn intersect(&mut self, peer: Self) {
        self.items = self.items.min(peer.items);
        self.bytes = self.bytes.min(peer.bytes);
    }
}

#[derive(Debug)]
pub(super) enum Message {
    Input(Box<Incoming>),
    // A single item that cannot fit on the intake rank cannot fit the
    // TP minimum. Other ranks only need its room to fail the transfer.
    Overloaded(u64),
    Withdraw(u64),
}

/// Only the intake rank inspects the segment before relay. Every peer
/// uses its result, including when a late retry names consumed pixels.
#[derive(Debug)]
pub(super) struct Incoming {
    pub ticket: Option<u64>,
    pub frames: Vec<Bytes>,
    pub request: ts_wire::Result<EncodeRequest>,
    pub bytes: Option<u64>,
    // Only the intake rank owns cleanup for refused inputs.
    pub segments: Vec<EncoderSegment>,
}

impl Incoming {
    pub(super) fn overloaded_room(&self, available: InputLimits) -> Option<u64> {
        let bytes = self.bytes?;
        let request = self.request.as_ref().ok()?;
        (available.items == 0 || bytes > available.bytes).then_some(request.bootstrap_room)
    }
}

pub(super) enum Refusal {
    Overloaded,
    InvalidTensor,
}

#[derive(Debug)]
struct State {
    free: InputLimits,
    released: Vec<u64>,
    // A replay can refer to an accepted segment that Python has yet to open.
    inodes: HashMap<u64, usize>,
}

pub(super) struct InputBudget {
    limits: InputLimits,
    state: Arc<Mutex<State>>,
}

impl InputBudget {
    pub(super) fn new(limits: InputLimits) -> Self {
        Self {
            limits,
            state: Arc::new(Mutex::new(State {
                free: limits,
                released: Vec::new(),
                inodes: HashMap::new(),
            })),
        }
    }

    pub(super) fn available(&self) -> InputLimits {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).free
    }

    pub(super) fn used(&self) -> InputLimits {
        let free = self.available();
        InputLimits {
            items: self.limits.items - free.items,
            bytes: self.limits.bytes - free.bytes,
        }
    }

    pub(super) fn discard(&self, segment: EncoderSegment) {
        let held = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .inodes
            .contains_key(&segment.inode);
        if !held {
            segment.discard();
        }
    }

    pub(super) fn released(&self) -> Vec<u64> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut state.released)
    }

    pub(super) fn receive(&self, mut frames: Vec<Bytes>) -> Message {
        use ts_wire::frames::{REQ_TYPE_ENCODE_TRACKED, REQ_TYPE_ENCODE_WITHDRAW};

        let mut ticket = None;
        if let [kind, id, ..] = &frames[..] {
            if let ([ty @ (REQ_TYPE_ENCODE_TRACKED | REQ_TYPE_ENCODE_WITHDRAW)], Ok(raw)) =
                (kind.as_ref(), id.as_ref().try_into())
            {
                let id = u64::from_le_bytes(raw);
                if *ty == REQ_TYPE_ENCODE_WITHDRAW {
                    return Message::Withdraw(id);
                }
                ticket = Some(id);
                frames.drain(..2);
            }
        }
        let request = ts_wire::decode_frames::<EncodeRequest>(&frames);
        let mut bytes = frames
            .iter()
            .try_fold(0u64, |sum, frame| sum.checked_add(frame.len() as u64));
        let mut segments = Vec::new();
        if let Ok(request) = &request {
            for handle in request
                .items
                .iter()
                .filter_map(|item| item.feature_shm.as_ref())
            {
                // Check the inode before an earlier admission can retire.
                // Keep inspecting after an error for cleanup of other items.
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let Some(segment) = EncoderSegment::inspect(handle) else {
                    bytes = None;
                    continue;
                };
                bytes = if state.inodes.contains_key(&segment.inode) {
                    None
                } else {
                    bytes.and_then(|total| total.checked_add(segment.bytes?))
                };
                segments.push(segment);
            }
        }
        Message::Input(Box::new(Incoming {
            ticket,
            request,
            bytes,
            frames,
            segments,
        }))
    }

    pub(super) fn reserve(
        &self,
        remaining: &mut InputLimits,
        ticket: Option<u64>,
        bytes: Option<u64>,
        segments: Vec<EncoderSegment>,
    ) -> Result<InputLease, (Refusal, Vec<EncoderSegment>)> {
        let Some(bytes) = bytes else {
            return Err((Refusal::InvalidTensor, segments));
        };
        if remaining.items == 0 || bytes > remaining.bytes {
            return Err((Refusal::Overloaded, segments));
        }
        // Spend only the common snapshot. A concurrent release is available
        // next round, so two ranks never disagree about the current batch.
        remaining.items -= 1;
        remaining.bytes -= bytes;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.free.items -= 1;
        state.free.bytes -= bytes;
        for segment in &segments {
            *state.inodes.entry(segment.inode).or_default() += 1;
        }
        Ok(InputLease {
            ticket,
            state: self.state.clone(),
            segments,
            bytes,
        })
    }
}

/// Keeps one input charged through its last use by the data plane.
#[derive(Debug)]
pub struct InputLease {
    pub(super) ticket: Option<u64>,
    state: Arc<Mutex<State>>,
    segments: Vec<EncoderSegment>,
    bytes: u64,
}

impl Drop for InputLease {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ticket) = self.ticket {
            state.released.push(ticket);
        }
        state.free.items += 1;
        state.free.bytes += self.bytes;
        for segment in &self.segments {
            if let Some(count) = state.inodes.get_mut(&segment.inode) {
                *count -= 1;
                if *count == 0 {
                    state.inodes.remove(&segment.inode);
                }
            }
        }
    }
}
