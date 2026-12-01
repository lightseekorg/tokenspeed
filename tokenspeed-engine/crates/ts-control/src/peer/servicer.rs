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

//! Holder-side Device pin gating and scheduler event construction.

use std::sync::atomic::{AtomicBool, Ordering};
use ts_scheduler::{PeerEventKind, PeerEventView, PeerLeaseView, PeerPageView, PeerTier};

/// Shared with the control thread, which closes this gate while holding the
/// scheduler lock, before its new Device publications become visible.
#[derive(Default)]
pub(super) struct DevicePinGate(AtomicBool);

impl DevicePinGate {
    pub(super) fn block(&self, blocked: bool) {
        self.0.store(blocked, Ordering::Release);
    }

    pub(super) fn allows(&self, pages: &[PeerPageView]) -> bool {
        !self.0.load(Ordering::Acquire) || pages.iter().all(|page| page.tier != PeerTier::Device)
    }
}

/// An event with nothing set, to fill in.
pub fn empty_event() -> PeerEventView {
    PeerEventView {
        kind: PeerEventKind::Lookup,
        lease: PeerLeaseView {
            reader: String::new(),
            id: 0,
        },
        prefix_hashes: Vec::new(),
        tokens: Vec::new(),
        max_tokens: 0,
        pages: Vec::new(),
        demote: false,
        num_tokens: 0,
        dispatch_us: 0,
        writable_us: 0,
        terminal_us: 0,
        checkpoint: Vec::new(),
        request_id: String::new(),
    }
}
