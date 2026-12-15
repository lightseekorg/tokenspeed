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

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use ts_scheduler::{
    CopyDestinationPage, PeerEventKind, PeerEventView, PeerLeaseView, PeerPageView, PeerTier,
};

/// Shared with the control thread, which closes this gate while holding the
/// scheduler lock, before its new Device publications become visible.
///
/// Tracks two independent safety fences:
/// - `block_all`: blocks every `PeerTier::Device` pin (used while replay retirements are pending).
/// - `unconfirmed_copies`: blocks ONLY the specific `(group_id, block_id)` Device pages
///   whose `pages_to_copy` device copies have not yet been confirmed by forward completion,
///   so `ts-peer-shards` can stay unlocked to answer `Lookup`, `Release`, and unrelated `Pin`
///   requests during `data_plane.execute()` instead of stalling for 100-400 ms.
#[derive(Default)]
pub(super) struct DevicePinGate {
    block_all: AtomicBool,
    has_unconfirmed_copies: AtomicBool,
    unconfirmed_copies: Mutex<Vec<(u64, u32, i32)>>,
}

impl DevicePinGate {
    pub(super) fn block(&self, blocked: bool) {
        self.block_all.store(blocked, Ordering::Release);
    }

    pub(super) fn record_unconfirmed_copies(
        &self,
        confirmed_at: u64,
        pages: &[CopyDestinationPage],
    ) {
        if pages.is_empty() {
            return;
        }
        let mut guard = self.unconfirmed_copies.lock();
        guard.extend(pages.iter().map(|p| (confirmed_at, p.group_id, p.block_id)));
        self.has_unconfirmed_copies.store(true, Ordering::Release);
    }

    pub(super) fn confirm_copies_through(&self, completed: u64) {
        if !self.has_unconfirmed_copies.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.unconfirmed_copies.lock();
        guard.retain(|(at, _, _)| *at > completed);
        if guard.is_empty() {
            self.has_unconfirmed_copies.store(false, Ordering::Release);
        }
    }

    pub(super) fn clear_unconfirmed_copies(&self) {
        if !self.has_unconfirmed_copies.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self.unconfirmed_copies.lock();
        guard.clear();
        self.has_unconfirmed_copies.store(false, Ordering::Release);
    }

    pub(super) fn allows(&self, pages: &[PeerPageView]) -> bool {
        if self.block_all.load(Ordering::Acquire) {
            return pages.iter().all(|page| page.tier != PeerTier::Device);
        }
        if !self.has_unconfirmed_copies.load(Ordering::Acquire) {
            return true;
        }
        let guard = self.unconfirmed_copies.lock();
        if guard.is_empty() {
            return true;
        }
        let fail_closed = guard.iter().any(|&(_, gid, _)| gid == u32::MAX);
        pages.iter().all(|page| {
            page.tier != PeerTier::Device
                || (!fail_closed
                    && !guard
                        .iter()
                        .any(|&(_, gid, bid)| gid == page.group_id && bid == page.block_id))
        })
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
        checkpoint: Vec::new(),
        request_id: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(tier: PeerTier, group_id: u32, block_id: i32) -> PeerPageView {
        PeerPageView {
            tier,
            group_id,
            slot: 0,
            block_id,
            slot_gen: 0,
        }
    }

    #[test]
    fn unconfirmed_copy_pages_gate_only_matching_device_blocks_until_confirmed() {
        let gate = DevicePinGate::default();
        let copy_dest = CopyDestinationPage {
            group_id: 1,
            block_id: 42,
        };
        gate.record_unconfirmed_copies(3, &[copy_dest]);

        // Unrelated Device pages and Host/Disk pages stay pinnable.
        assert!(gate.allows(&[
            page(PeerTier::Device, 0, 42),
            page(PeerTier::Device, 1, 41),
            page(PeerTier::Host, 1, 42),
            page(PeerTier::Disk, 1, 42),
        ]));
        // Exact unconfirmed Device copy destination is blocked.
        assert!(!gate.allows(&[page(PeerTier::Device, 1, 41), page(PeerTier::Device, 1, 42),]));

        // Earlier forward completion does not clear forward 3's gate.
        gate.confirm_copies_through(2);
        assert!(!gate.allows(&[page(PeerTier::Device, 1, 42)]));

        // Confirming forward 3 releases the gate cleanly.
        gate.confirm_copies_through(3);
        assert!(gate.allows(&[page(PeerTier::Device, 1, 42)]));
        assert!(!gate.has_unconfirmed_copies.load(Ordering::Acquire));
    }

    #[test]
    fn unknown_copy_group_sentinel_fails_closed_for_device_only() {
        let gate = DevicePinGate::default();
        gate.record_unconfirmed_copies(
            5,
            &[CopyDestinationPage {
                group_id: u32::MAX,
                block_id: -1,
            }],
        );
        assert!(!gate.allows(&[page(PeerTier::Device, 0, 1)]));
        assert!(gate.allows(&[page(PeerTier::Host, 0, 1), page(PeerTier::Disk, 0, 1)]));
        gate.confirm_copies_through(5);
        assert!(gate.allows(&[page(PeerTier::Device, 0, 1)]));
    }

    #[test]
    fn clear_unconfirmed_copies_releases_copy_gates_without_disturbing_block_all() {
        let gate = DevicePinGate::default();
        gate.record_unconfirmed_copies(
            9,
            &[CopyDestinationPage {
                group_id: 0,
                block_id: 7,
            }],
        );
        assert!(!gate.allows(&[page(PeerTier::Device, 0, 7)]));
        gate.clear_unconfirmed_copies();
        assert!(gate.allows(&[page(PeerTier::Device, 0, 7)]));
        assert!(!gate.has_unconfirmed_copies.load(Ordering::Acquire));

        // `block_all` (replay retirement fence) stays independent of copy-gate clear.
        gate.block(true);
        gate.record_unconfirmed_copies(
            10,
            &[CopyDestinationPage {
                group_id: 0,
                block_id: 8,
            }],
        );
        gate.clear_unconfirmed_copies();
        assert!(!gate.allows(&[page(PeerTier::Device, 0, 8)]));
        gate.block(false);
        assert!(gate.allows(&[page(PeerTier::Device, 0, 8)]));
    }
}
