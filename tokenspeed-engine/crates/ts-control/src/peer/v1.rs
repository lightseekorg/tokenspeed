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

//! Versioned messages for checkpoint-bound peer reads.
use super::wire::Prompt;
use crate::codec::{ByteSink, Reader, Sha256Writer, SinkWriter, Writer};
use std::collections::HashSet;
use ts_scheduler::{PeerPageView, PeerTier};

/// SHA-256 of the canonical representation agreed by the endpoints.
pub type Digest = [u8; 32];
// Wire revision 3 adds Disk-tier source pages pushed through each member's
// push endpoint while preserving revision 2's bounded submission window.
// Revision 5 makes an uncertain DONE a member-local retirement barrier.
// Revision 6 carries Disk allocation generations and byte-scaled submit windows.
const VERSION: u8 = 6;
pub(super) const SUBMIT_WINDOW: std::time::Duration = std::time::Duration::from_secs(30);
pub(super) const MAX_SUBMIT_WINDOW: std::time::Duration = std::time::Duration::from_secs(3600);
const MAX_FRAME: usize = 16 << 20;
const MAX_TOKENS: usize = 1 << 20;
pub(super) const MAX_MANIFEST_ROWS: usize = 1 << 16;

/// A specific generation of a replica. The name includes its DP rank.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Generation {
    /// Public reply address.
    pub name: String,
    /// Process generation.
    pub incarnation: u64,
    /// Registered layout generation within this process.
    pub epoch: u64,
}

/// The identity of one attempt. Retries use the same key.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Key {
    /// Replica that owns the destination.
    pub reader: Generation,
    /// Replica that owns the source.
    pub holder: Generation,
    /// Monotonic reader lease id.
    pub lease: u64,
}

/// A holder-issued offer with its exact checkpoint and canonical page digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Offer {
    /// Never reused within a holder incarnation.
    pub id: u64,
    /// Cacheable tokens at the offered checkpoint.
    pub end: i32,
    /// Hash of the immutable source manifest.
    pub manifest: Digest,
    /// Time each reader may use to submit the offered transfer.
    pub submit_ms: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Sticky release disposition.
pub enum Disposition {
    /// All readers retired successfully.
    Complete,
    /// Reader abandoned this offer.
    Abort,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Result of a close request at the holder.
pub enum Closure {
    /// All references removed with this disposition.
    Closed,
    /// Issued and retired beyond the ACK replay window.
    Gone,
    /// No evidence of closure.
    Unknown,
    /// Holder generation changed.
    Stale,
    /// Original disposition or offer differs.
    Conflict,
}

/// One message after DP dispatch. Layout describes registered members; role and
/// capability bits are carried inside the immutable versioned descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// Probe for a one- or eight-member source usable by a TP8 P reader.
    LayoutReq(u64, String),
    /// Query id, holder generation, semantic digest, layout digest, descriptor.
    LayoutReply(u64, Generation, Digest, Digest, Vec<u8>),
    /// Query bound to semantics, reader layout and holder layout.
    Lookup(Key, Digest, Digest, Digest, Prompt),
    /// None is a miss; a hit binds the prefix identity and full source manifest.
    Offered(Key, Option<(Offer, Digest, Vec<PeerPageView>)>),
    /// Acquire exactly this offer.
    Pin(Key, Offer),
    /// The exact unpinned offer expired. Only a fresh offer id may authorize a read.
    Expired(Key, Offer),
    /// A grant requires every source member to have pinned.
    Grant(Key, Offer, bool),
    /// Terminal reader disposition.
    Release(Key, u64, Disposition),
    /// Closure evidence from the original holder.
    Ack(Key, u64, Disposition, Closure),
}

fn string(r: &mut Reader<'_>, max: usize) -> Option<String> {
    let b = r.bytes()?;
    if b.is_empty() || b.len() > max {
        return None;
    }
    Some(std::str::from_utf8(b).ok()?.to_owned())
}
fn nonzero(r: &mut Reader<'_>) -> Option<u64> {
    r.u64().filter(|v| *v != 0)
}
impl Generation {
    fn put<S: ByteSink>(&self, w: &mut SinkWriter<S>) {
        w.bytes(self.name.as_bytes());
        w.u64(self.incarnation);
        w.u64(self.epoch);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        Some(Self {
            name: string(r, 512)?,
            incarnation: nonzero(r)?,
            epoch: nonzero(r)?,
        })
    }
}
impl Key {
    pub(super) fn put<S: ByteSink>(&self, w: &mut SinkWriter<S>) {
        self.reader.put(w);
        w.u64(self.lease);
        self.holder.put(w);
    }
    pub(super) fn get(r: &mut Reader<'_>) -> Option<Self> {
        Some(Self {
            reader: Generation::get(r)?,
            lease: nonzero(r)?,
            holder: Generation::get(r)?,
        })
    }
}
impl Offer {
    /// Negotiated transfer submission window for this offer.
    pub fn submit_window(&self) -> std::time::Duration {
        std::time::Duration::from_millis(u64::from(self.submit_ms))
    }

    /// Negotiated submission window in milliseconds for `bytes` of offered payload.
    pub fn window_ms(bytes: u64) -> u32 {
        ts_wire::peer::transfer_timeout(bytes, SUBMIT_WINDOW)
            .min(MAX_SUBMIT_WINDOW)
            .as_millis() as u32
    }

    fn put<S: ByteSink>(&self, w: &mut SinkWriter<S>) {
        w.u64(self.id);
        w.i64(i64::from(self.end));
        w.fixed(&self.manifest);
        w.u32(self.submit_ms);
    }
    fn get(r: &mut Reader<'_>) -> Option<Self> {
        let id = nonzero(r)?;
        let end = i32::try_from(r.i64()?).ok()?;
        if !(1..=MAX_TOKENS as i32).contains(&end) {
            return None;
        }
        let manifest = r.array()?;
        let submit_ms = r.u32()?;
        if !(Self::window_ms(0)..=Self::window_ms(u64::MAX)).contains(&submit_ms) {
            return None;
        }
        Some(Self {
            id,
            end,
            manifest,
            submit_ms,
        })
    }
}

pub(super) fn put_pages<S: ByteSink>(w: &mut SinkWriter<S>, pages: &[PeerPageView]) {
    w.count(pages.len());
    for p in pages {
        w.u32(p.group_id);
        w.i64(i64::from(p.slot));
        w.u8(if p.tier == PeerTier::Device {
            0
        } else if p.tier == PeerTier::Host {
            1
        } else {
            2
        });
        w.i64(i64::from(p.block_id));
        w.u64(p.slot_gen);
    }
}
fn pages(r: &mut Reader<'_>) -> Option<Vec<PeerPageView>> {
    let n = r.count()?;
    // Each encoded page row is 29 bytes (u32 + i64 + u8 + i64 + u64). Reject
    // frames that cannot hold `n` rows before preallocating.
    if n == 0 || n > MAX_MANIFEST_ROWS || n > r.remaining() / 29 {
        return None;
    }
    let mut result: Vec<PeerPageView> = Vec::with_capacity(n);
    let mut prev: Option<(u32, i32)> = None;
    let mut seen: Option<HashSet<(u32, i32)>> = None;
    for _ in 0..n {
        let group_id = r.u32()?;
        let slot = i32::try_from(r.i64()?).ok()?;
        let tier = match r.u8()? {
            0 => PeerTier::Device,
            1 => PeerTier::Host,
            2 => PeerTier::Disk,
            _ => return None,
        };
        let block_id = i32::try_from(r.i64()?).ok()?;
        let slot_gen = r.u64()?;
        if slot < 0 || block_id <= 0 || (slot_gen != 0) != (tier == PeerTier::Disk) {
            return None;
        }
        let key = (group_id, slot);
        if let Some(set) = seen.as_mut() {
            if !set.insert(key) {
                return None;
            }
        } else if let Some(last) = prev {
            if key == last {
                return None;
            }
            if key < last {
                let mut set = HashSet::with_capacity(n);
                for p in &result {
                    set.insert((p.group_id, p.slot));
                }
                if !set.insert(key) {
                    return None;
                }
                seen = Some(set);
            }
        }
        prev = Some(key);
        result.push(PeerPageView {
            group_id,
            slot,
            tier,
            block_id,
            slot_gen,
        });
    }
    Some(result)
}
fn disposition(r: &mut Reader<'_>) -> Option<Disposition> {
    match r.u8()? {
        0 => Some(Disposition::Complete),
        1 => Some(Disposition::Abort),
        _ => None,
    }
}
impl Message {
    /// The existing two-frame DP transport uses r for replies and q for requests.
    pub fn reply(&self) -> bool {
        matches!(
            self,
            Self::LayoutReply(..)
                | Self::Offered(..)
                | Self::Grant(..)
                | Self::Expired(..)
                | Self::Ack(..)
        )
    }
    /// Canonical little-endian encoding into any streaming sink.
    pub(crate) fn encode_into<S: ByteSink>(&self, w: &mut SinkWriter<S>) {
        use Message::*;
        let tag = match self {
            LayoutReq(..) => 0x10,
            LayoutReply(..) => 0x11,
            Lookup(..) => 0x12,
            Offered(..) => 0x13,
            Pin(..) => 0x14,
            Grant(..) => 0x15,
            Expired(..) => 0x16,
            Release(..) => 0x17,
            Ack(..) => 0x18,
        };
        w.u8(tag);
        w.u8(VERSION);
        match self {
            LayoutReq(query, name) => {
                w.u64(*query);
                w.bytes(name.as_bytes());
            }
            LayoutReply(query, g, s, l, descriptor) => {
                w.u64(*query);
                g.put(w);
                w.fixed(s);
                w.fixed(l);
                w.bytes(descriptor);
            }
            Lookup(k, s, rl, hl, p) => {
                k.put(w);
                w.fixed(s);
                w.fixed(rl);
                w.fixed(hl);
                w.i64(i64::from(p.max_tokens));
                w.count(p.prefix_hashes.len());
                for h in &p.prefix_hashes {
                    w.bytes(h.as_bytes());
                }
                w.i32s(&p.tokens);
            }
            Offered(k, o) => {
                k.put(w);
                w.option(o.as_ref(), |w, (o, prefix, pages)| {
                    o.put(w);
                    w.fixed(prefix);
                    put_pages(w, pages);
                });
            }
            Pin(k, o) | Expired(k, o) => {
                k.put(w);
                o.put(w);
            }
            Grant(k, o, ok) => {
                k.put(w);
                o.put(w);
                w.flag(*ok);
            }
            Release(k, o, d) => {
                k.put(w);
                w.u64(*o);
                w.u8(*d as u8);
            }
            Ack(k, o, d, c) => {
                k.put(w);
                w.u64(*o);
                w.u8(*d as u8);
                w.u8(*c as u8);
            }
        }
    }
    /// Canonical SHA-256 digest of `self.encode()` without allocating a frame buffer.
    pub(crate) fn sha256(&self) -> Digest {
        let mut w = Sha256Writer::new_sha256();
        self.encode_into(&mut w);
        w.finish_sha256()
    }
    /// Canonical little-endian encoding, beginning with the tag and version.
    pub fn encode(&self) -> Vec<u8> {
        use Message::*;
        let cap = match self {
            Lookup(k, _, _, _, p) => {
                let hashes_bytes = p.prefix_hashes.iter().fold(0usize, |acc, h| {
                    acc.saturating_add(8usize.saturating_add(h.len()))
                });
                2usize
                    .saturating_add(24)
                    .saturating_add(k.reader.name.len())
                    .saturating_add(8)
                    .saturating_add(24)
                    .saturating_add(k.holder.name.len())
                    .saturating_add(96)
                    .saturating_add(8)
                    .saturating_add(8)
                    .saturating_add(hashes_bytes)
                    .saturating_add(8)
                    .saturating_add(p.tokens.len().saturating_mul(4))
            }
            Offered(k, o) => {
                let body = o.as_ref().map_or(1usize, |(_, _, pages)| {
                    (1 + 8 + 8 + 32 + 4 + 32 + 8usize)
                        .saturating_add(pages.len().saturating_mul(29))
                });
                2usize
                    .saturating_add(24)
                    .saturating_add(k.reader.name.len())
                    .saturating_add(8)
                    .saturating_add(24)
                    .saturating_add(k.holder.name.len())
                    .saturating_add(body)
            }
            _ => 128,
        };
        let mut w = Writer::with_capacity(cap);
        self.encode_into(&mut w);
        w.finish()
    }
    /// Decode bounded fields and require a complete frame, including its direction.
    pub fn decode(payload: &[u8], reply: bool) -> Option<Self> {
        if payload.len() > MAX_FRAME {
            return None;
        }
        let mut r = Reader::new(payload);
        let tag = r.u8()?;
        if r.u8()? != VERSION {
            return None;
        }
        let msg = match tag {
            0x10 => {
                let id = nonzero(&mut r)?;
                let name = string(&mut r, 512)?;
                Self::LayoutReq(id, name)
            }
            0x11 => {
                let id = nonzero(&mut r)?;
                let gen = Generation::get(&mut r)?;
                let s = r.array()?;
                let l = r.array()?;
                let d = r.bytes()?;
                if d.is_empty() {
                    return None;
                }
                Self::LayoutReply(id, gen, s, l, d.to_vec())
            }
            0x12 => {
                let k = Key::get(&mut r)?;
                let s = r.array()?;
                let rl = r.array()?;
                let hl = r.array()?;
                let max_tokens = i32::try_from(r.i64()?).ok()?;
                if !(1..=MAX_TOKENS as i32).contains(&max_tokens) {
                    return None;
                }
                let n = r.count()?;
                // Each non-empty string takes at least 9 bytes (8-byte length + >=1 byte).
                if n > max_tokens as usize || n > r.remaining() / 9 {
                    return None;
                }
                let mut prefix_hashes = Vec::with_capacity(n);
                for _ in 0..n {
                    prefix_hashes.push(string(&mut r, 128)?);
                }
                let tokens = r.i32s()?;
                if tokens.len() != max_tokens as usize {
                    return None;
                }
                Self::Lookup(
                    k,
                    s,
                    rl,
                    hl,
                    Prompt {
                        prefix_hashes,
                        tokens,
                        max_tokens,
                    },
                )
            }
            0x13 => Self::Offered(
                Key::get(&mut r)?,
                r.option(|r| Some((Offer::get(r)?, r.array()?, pages(r)?)))?,
            ),
            0x14 => Self::Pin(Key::get(&mut r)?, Offer::get(&mut r)?),
            0x15 => Self::Grant(Key::get(&mut r)?, Offer::get(&mut r)?, r.flag()?),
            0x16 => Self::Expired(Key::get(&mut r)?, Offer::get(&mut r)?),
            0x17 => Self::Release(Key::get(&mut r)?, nonzero(&mut r)?, disposition(&mut r)?),
            0x18 => Self::Ack(
                Key::get(&mut r)?,
                nonzero(&mut r)?,
                disposition(&mut r)?,
                match r.u8()? {
                    0 => Closure::Closed,
                    1 => Closure::Gone,
                    2 => Closure::Unknown,
                    3 => Closure::Stale,
                    4 => Closure::Conflict,
                    _ => return None,
                },
            ),
            _ => return None,
        };
        if msg.reply() != reply {
            return None;
        }
        r.finish(msg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generation(name: &str) -> Generation {
        Generation {
            name: name.to_owned(),
            incarnation: 2,
            epoch: 1,
        }
    }

    #[test]
    fn negotiated_submit_window_scales_for_multi_gib_offers() {
        let offer = Offer {
            id: 1,
            end: 1 << 20,
            manifest: [0; 32],
            submit_ms: Offer::window_ms(16 << 30),
        };
        let mut writer = Writer::new();
        offer.put(&mut writer);
        let wire = writer.finish();
        let decoded = Offer::get(&mut Reader::new(&wire)).unwrap();
        assert_eq!(decoded.submit_window().as_secs(), 66);
    }

    #[test]
    fn all_tags_reject_truncation_tail_wrong_version_and_wrong_direction() {
        let key = Key {
            reader: generation("r:12"),
            holder: generation("h:34"),
            lease: 5,
        };
        let offer = Offer {
            id: 6,
            end: 1,
            manifest: [8; 32],
            submit_ms: Offer::window_ms(16 << 30),
        };
        let page = PeerPageView {
            group_id: 0,
            slot: 0,
            tier: PeerTier::Host,
            block_id: 3,
            slot_gen: 0,
        };
        let disk_page = PeerPageView {
            group_id: 0,
            slot: 1,
            tier: PeerTier::Disk,
            block_id: 4,
            slot_gen: 1,
        };
        let frames = [
            Message::LayoutReq(1, "r:12".into()),
            Message::LayoutReply(1, key.holder.clone(), [2; 32], [3; 32], vec![0]),
            Message::Lookup(
                key.clone(),
                [1; 32],
                [2; 32],
                [3; 32],
                Prompt {
                    prefix_hashes: vec![],
                    tokens: vec![7],
                    max_tokens: 1,
                },
            ),
            Message::Offered(
                key.clone(),
                Some((offer.clone(), [4; 32], vec![page, disk_page])),
            ),
            Message::Pin(key.clone(), offer.clone()),
            Message::Grant(key.clone(), offer.clone(), true),
            Message::Expired(key.clone(), offer),
            Message::Release(key.clone(), 6, Disposition::Abort),
            Message::Ack(key, 6, Disposition::Abort, Closure::Closed),
        ];
        for (tag, m) in [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18]
            .into_iter()
            .zip(&frames)
        {
            let mut bytes = m.encode();
            assert_eq!(bytes[..2], [tag, VERSION]);
            assert_eq!(Message::decode(&bytes, m.reply()).as_ref(), Some(m));
            assert!(Message::decode(&bytes, !m.reply()).is_none());
            for end in 0..bytes.len() {
                assert!(Message::decode(&bytes[..end], m.reply()).is_none());
            }
            bytes.push(0);
            assert!(Message::decode(&bytes, m.reply()).is_none());
            bytes.pop();
            bytes[1] = VERSION - 1;
            assert!(Message::decode(&bytes, m.reply()).is_none());
        }
    }
    #[test]
    fn discovery_bytes_are_stable_and_never_decode_as_a_legacy_request() {
        let query = Message::LayoutReq(1, "a:1".into());
        let golden = [
            0x10, 6, 1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, b'a', b':', b'1',
        ];
        assert_eq!(query.encode(), golden);
        assert!(Message::decode(&[0], false).is_none());
    }

    #[test]
    fn offer_manifest_round_trips_at_row_limit_and_rejects_one_beyond() {
        let key = Key {
            reader: generation("reader:1"),
            holder: generation("holder:2"),
            lease: 1,
        };
        let offer = Offer {
            id: 1,
            end: 65_536,
            manifest: [9; 32],
            submit_ms: Offer::window_ms(65_536 * 64),
        };
        let make_pages = |count: usize| -> Vec<PeerPageView> {
            (0..count)
                .map(|i| PeerPageView {
                    group_id: 0,
                    slot: i as i32,
                    tier: PeerTier::Host,
                    block_id: (i + 1) as i32,
                    slot_gen: 0,
                })
                .collect()
        };
        let exact = Message::Offered(
            key.clone(),
            Some((offer.clone(), [4; 32], make_pages(MAX_MANIFEST_ROWS))),
        );
        let decoded = Message::decode(&exact.encode(), true);
        assert_eq!(decoded.as_ref(), Some(&exact));

        let over = Message::Offered(
            key,
            Some((offer, [4; 32], make_pages(MAX_MANIFEST_ROWS + 1))),
        );
        assert!(Message::decode(&over.encode(), true).is_none());
    }

    #[test]
    fn offer_manifest_decode_handles_sorted_unsorted_and_duplicate_rows() {
        let key = Key {
            reader: generation("reader:1"),
            holder: generation("holder:2"),
            lease: 2,
        };
        let offer = Offer {
            id: 2,
            end: 512,
            manifest: [7; 32],
            submit_ms: Offer::window_ms(512 * 64),
        };
        let p = |group_id, slot, block_id| PeerPageView {
            group_id,
            slot,
            tier: PeerTier::Host,
            block_id,
            slot_gen: 0,
        };
        // Out-of-order unique rows decode cleanly via fallback set.
        let unsorted = Message::Offered(
            key.clone(),
            Some((
                offer.clone(),
                [5; 32],
                vec![p(1, 2, 10), p(0, 1, 2), p(0, 0, 1), p(1, 0, 8)],
            )),
        );
        assert_eq!(Message::decode(&unsorted.encode(), true), Some(unsorted));

        // Adjacent duplicate rejected on sorted fast path.
        let adj_dup = Message::Offered(
            key.clone(),
            Some((offer.clone(), [5; 32], vec![p(0, 0, 1), p(0, 0, 2)])),
        );
        assert!(Message::decode(&adj_dup.encode(), true).is_none());

        // Non-adjacent duplicate rejected on unsorted fallback path.
        let non_adj_dup = Message::Offered(
            key.clone(),
            Some((
                offer.clone(),
                [5; 32],
                vec![p(0, 1, 2), p(1, 0, 3), p(0, 0, 1), p(0, 1, 4)],
            )),
        );
        assert!(Message::decode(&non_adj_dup.encode(), true).is_none());

        // Truncated Lookup / Offered claiming large counts reject immediately.
        let mut trunc_lookup = Writer::new();
        trunc_lookup.u8(0x12);
        trunc_lookup.u8(VERSION);
        key.put(&mut trunc_lookup);
        trunc_lookup.fixed(&[1; 32]);
        trunc_lookup.fixed(&[2; 32]);
        trunc_lookup.fixed(&[3; 32]);
        trunc_lookup.i64(MAX_TOKENS as i64);
        trunc_lookup.count(MAX_TOKENS);
        assert!(Message::decode(&trunc_lookup.finish(), false).is_none());

        let mut trunc_offered = Writer::new();
        trunc_offered.u8(0x13);
        trunc_offered.u8(VERSION);
        key.put(&mut trunc_offered);
        trunc_offered.flag(true);
        offer.put(&mut trunc_offered);
        trunc_offered.fixed(&[4; 32]);
        trunc_offered.count(MAX_MANIFEST_ROWS);
        assert!(Message::decode(&trunc_offered.finish(), true).is_none());
    }
}
