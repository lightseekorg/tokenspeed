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

//! EPD: an encode node runs the vision tower and writes each multimodal
//! item's embedding into the prefill node's receive buffers over Mooncake.
//!
//! One item is one room. A prefill rank finds the encode rank it pairs with
//! through the encode node's bootstrap server (contiguous blocks of prefill
//! ranks share one encode rank), registers with it once, and per item tells
//! it where to write and how much ([`TransferInfo`]); the encode rank writes
//! once every prefill rank of its block asked, and pushes each a status.
//! With row sharding each prefill rank receives only its share of an
//! image's rows ([`shard_rows`]) and the ranks rebuild the rest among
//! themselves.
//!
//! Lease identities and retirement messages require matching E/P versions.

mod http_data;
#[cfg(test)]
mod live_tests;
pub mod pool;
pub mod receiver;
pub mod sender;

use bytes::Bytes;

use crate::{net::ascii, status::TransferPoll, wire::WireError};

/// The room a registration names in place of an item's.
const REGISTER_ROOM: &[u8] = b"None";

/// Abandon an item for which prefill never published a destination.
/// The room identifies the attempt, the sender id scopes it to one process.
const DROP_PENDING: &[u8] = b"DropPendingEmbedding";

fn drop_pending_frames(sender_id: &Bytes, room: u64) -> Vec<Bytes> {
    vec![
        Bytes::from_static(DROP_PENDING),
        sender_id.clone(),
        ascii(room),
    ]
}

fn pending_drop(frames: &[Bytes]) -> Option<(&[u8], u64)> {
    let [op, sender, room] = frames else {
        return None;
    };
    if op.as_ref() != DROP_PENDING {
        return None;
    }
    Some((sender, crate::net::parse_uint(room, u64::MAX)?))
}

/// A balanced contiguous row shard of `span` rows over `size` ranks: this
/// rank's `(row_start, row_count)` (`shard_rows`). The first `span % size`
/// ranks get one extra row; the shards tile `[0, span)` in rank order. Both
/// ends of a transfer derive their geometry from this one function. A shard
/// may be empty when `span < size`.
pub fn shard_rows(span: i64, rank: i64, size: i64) -> (i64, i64) {
    let (base, rem) = (span / size, span % size);
    let start = rank * base + rank.min(rem);
    let count = base + i64::from(rank < rem);
    (start, count)
}

fn pointer(value: u64) -> Bytes {
    // struct.pack("Q"): native order.
    Bytes::copy_from_slice(&value.to_ne_bytes())
}

/// A prefill rank's one registration with an encode rank
/// (`EmbeddingArgsRegisterInfo`): where to push its statuses.
pub fn registration_frames(
    endpoint: &str,
    port: u16,
    session_id: &str,
    embedding_base: u64,
    deepstack_base: u64,
) -> Vec<Bytes> {
    vec![
        Bytes::from_static(REGISTER_ROOM),
        ascii(endpoint),
        ascii(port),
        ascii(session_id),
        pointer(embedding_base),
        pointer(deepstack_base),
    ]
}

/// Whether `frames` is a registration rather than a pre-allocation.
pub fn is_registration(frames: &[Bytes]) -> bool {
    frames
        .first()
        .is_some_and(|room| room.as_ref() == REGISTER_ROOM)
}

/// A prefill rank's request for one item's rows (`EmbeddingTransferInfo`):
/// where to write them and how many.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferInfo {
    /// The item's room.
    pub room: u64,
    /// Incarnation of the receiver; independent of reused transport addresses.
    pub receiver_id: String,
    /// Monotonic receive lease number within that incarnation.
    pub generation: u64,
    /// The HTTP RVQ data listener; absent in the original Mooncake wire.
    pub http_port: Option<u16>,
    /// Where the prefill rank's status socket listens.
    pub endpoint: String,
    /// Its port.
    pub port: u16,
    /// Its transfer session.
    pub session_id: String,
    /// Where its rows land. HTTP identifies a logical slot, never an address.
    pub embedding_ptr: u64,
    /// Where its deepstack rows land; 0 without deepstack.
    pub deepstack_ptr: u64,
    /// The rows it receives (its shard's).
    pub rows: i64,
    /// Elements per row.
    pub hidden: i64,
    /// The rows' dtype (`str(torch.dtype)`).
    pub dtype: String,
    /// It receives deepstack rows too.
    pub has_deepstack: bool,
    /// The prefill ranks the encode rank waits for before it writes.
    pub fanout: i64,
    /// Its shard's first row within the image.
    pub row_start: i64,
    /// The image's rows: the token-count check of both ends.
    pub span: i64,
}

impl TransferInfo {
    /// The request's frames.
    pub fn to_frames(&self) -> Vec<Bytes> {
        let mut frames = vec![
            ascii(self.room),
            ascii(&self.endpoint),
            ascii(self.port),
            ascii(&self.session_id),
            pointer(self.embedding_ptr),
            pointer(self.deepstack_ptr),
            ascii(self.rows),
            ascii(self.hidden),
            ascii(&self.dtype),
            Bytes::from_static(if self.has_deepstack { b"1" } else { b"0" }),
            ascii(self.fanout),
            ascii(self.row_start),
            ascii(self.span),
            ascii(&self.receiver_id),
            ascii(self.generation),
        ];
        if let Some(port) = self.http_port {
            frames.push(ascii(port));
        }
        frames
    }

    /// Parse a request (`EmbeddingTransferInfo.from_zmq`).
    pub fn from_frames(frames: &[Bytes]) -> Result<Self, WireError> {
        if !matches!(frames.len(), 15 | 16) {
            return Err(WireError(format!(
                "malformed EmbeddingTransferInfo frame: {} parts, expected 15 or 16",
                frames.len()
            )));
        }
        let text = |index: usize, name: &str| {
            std::str::from_utf8(&frames[index])
                .ok()
                .filter(|text| text.is_ascii())
                .map(str::to_owned)
                .ok_or_else(|| WireError(format!("{name} must be ASCII")))
        };
        let int = |index: usize, name: &str| -> Result<i64, WireError> {
            text(index, name)?
                .parse()
                .map_err(|_| WireError(format!("{name} is not an integer")))
        };
        // A room is a `u64` on both ends: ingress accepts the full range, and
        // a room with the high bit set must round-trip like any other.
        let uint = |index: usize, name: &str| -> Result<u64, WireError> {
            text(index, name)?
                .parse()
                .map_err(|_| WireError(format!("{name} is not an unsigned integer")))
        };
        let ptr = |index: usize, name: &str| -> Result<u64, WireError> {
            let bytes: [u8; 8] = frames[index]
                .as_ref()
                .try_into()
                .map_err(|_| WireError(format!("{name} must be 8 bytes")))?;
            Ok(u64::from_ne_bytes(bytes))
        };
        Ok(Self {
            room: uint(0, "room")?,
            endpoint: text(1, "endpoint")?,
            port: u16::try_from(int(2, "port")?)
                .map_err(|_| WireError("invalid port".to_owned()))?,
            session_id: text(3, "session")?,
            embedding_ptr: ptr(4, "embedding pointer")?,
            deepstack_ptr: ptr(5, "deepstack pointer")?,
            rows: int(6, "rows")?,
            hidden: int(7, "hidden")?,
            dtype: text(8, "dtype")?,
            has_deepstack: frames[9].as_ref() == b"1",
            fanout: int(10, "fanout")?,
            row_start: int(11, "row_start")?,
            span: int(12, "span")?,
            receiver_id: text(13, "receiver identity")?,
            generation: text(14, "generation")?
                .parse()
                .map_err(|_| WireError("invalid generation".to_owned()))?,
            http_port: if frames.len() == 16 {
                Some(
                    u16::try_from(int(15, "HTTP port")?)
                        .ok()
                        .filter(|port| *port > 0)
                        .ok_or_else(|| WireError("invalid HTTP port".to_owned()))?,
                )
            } else {
                None
            },
        })
    }
}

/// A reply scoped to one receive lease, from its expected encode rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// The item's room.
    pub room: u64,
    /// The receiver incarnation.
    pub receiver_id: String,
    /// The receive lease number.
    pub generation: u64,
    /// The encode rank.
    pub rank: i64,
    /// None acknowledges cancellation after every possible write retired.
    pub status: Option<TransferPoll>,
}

impl Reply {
    /// Reply to exactly the destination lease carried by `info`.
    pub fn new(info: &TransferInfo, rank: i64, status: Option<TransferPoll>) -> Self {
        Self {
            room: info.room,
            receiver_id: info.receiver_id.clone(),
            generation: info.generation,
            rank,
            status,
        }
    }

    /// Encode a status or a retirement acknowledgment.
    pub fn to_frames(&self) -> Vec<Bytes> {
        vec![
            ascii(self.room),
            self.status.map_or_else(
                || Bytes::from_static(b"Retired"),
                |status| ascii(status as i64),
            ),
            ascii(self.rank),
            ascii(&self.receiver_id),
            ascii(self.generation),
        ]
    }

    /// Parse a reply. Legacy room-only replies cannot establish lease ownership.
    pub fn from_frames(frames: &[Bytes]) -> Result<Self, WireError> {
        let [room, status, rank, receiver, generation] = frames else {
            return Err(WireError("an EPD reply has 5 frames".to_owned()));
        };
        fn number<T: std::str::FromStr>(frame: &Bytes) -> Result<T, WireError> {
            std::str::from_utf8(frame)
                .ok()
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| WireError("invalid EPD reply number".to_owned()))
        }
        let status = if status.as_ref() == b"Retired" {
            None
        } else {
            Some(
                TransferPoll::from_wire(number(status)?)
                    .ok_or_else(|| WireError("unknown EPD status".to_owned()))?,
            )
        };
        Ok(Self {
            room: number(room)?,
            status,
            rank: number(rank)?,
            receiver_id: std::str::from_utf8(receiver)
                .map_err(|_| WireError("invalid receiver identity".to_owned()))?
                .to_owned(),
            generation: number(generation)?,
        })
    }
}

impl TransferInfo {
    /// Revoke this lease. Retries carry the same identity and reply route.
    pub fn cancel_frames(&self) -> Vec<Bytes> {
        let mut frames = vec![Bytes::from_static(b"CancelEmbedding")];
        frames.extend(self.to_frames());
        frames
    }

    /// Whether a control message revokes a receive lease.
    pub fn is_cancel(frames: &[Bytes]) -> bool {
        frames
            .first()
            .is_some_and(|frame| frame.as_ref() == b"CancelEmbedding")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_tile_the_span_in_rank_order() {
        for (span, size) in [(10, 3), (2, 4), (0, 2), (7, 1), (16, 4)] {
            let mut next = 0;
            for rank in 0..size {
                let (start, count) = shard_rows(span, rank, size);
                assert_eq!(start, next, "span {span} size {size} rank {rank}");
                next += count;
            }
            assert_eq!(next, span);
        }
        assert_eq!(shard_rows(10, 0, 3), (0, 4));
        assert_eq!(shard_rows(10, 2, 3), (7, 3));
        assert_eq!(shard_rows(2, 3, 4), (2, 0));
    }

    #[test]
    fn a_transfer_request_round_trips() {
        let info = TransferInfo {
            room: 42,
            receiver_id: "receiver".to_owned(),
            generation: 1,
            http_port: None,
            endpoint: "10.0.0.2".to_owned(),
            port: 7001,
            session_id: "10.0.0.2:15000".to_owned(),
            embedding_ptr: 0x7f00_0000_1000,
            deepstack_ptr: 0,
            rows: 3,
            hidden: 1024,
            dtype: "torch.bfloat16".to_owned(),
            has_deepstack: false,
            fanout: 2,
            row_start: 4,
            span: 7,
        };
        let frames = info.to_frames();
        assert_eq!(frames.len(), 15);
        assert!(!is_registration(&frames));
        assert_eq!(TransferInfo::from_frames(&frames), Ok(info.clone()));
        assert!(TransferInfo::from_frames(&frames[..12]).is_err());
        let registration = registration_frames("10.0.0.2", 7001, "s", 0, 0);
        assert!(is_registration(&registration));
        assert_eq!(registration.len(), 6);
        for status in [
            Some(TransferPoll::Success),
            Some(TransferPoll::Failed),
            None,
        ] {
            let reply = Reply::new(&info, 1, status);
            assert_eq!(Reply::from_frames(&reply.to_frames()), Ok(reply));
        }
        assert!(Reply::from_frames(&[ascii(42), ascii(4), ascii(1)]).is_err());
        // A room is a u64 on both ends: the high bit and u64::MAX round-trip
        // through the destination, the cancel and the reply.
        for room in [1u64 << 63, (1u64 << 63) + 5, u64::MAX] {
            let high = TransferInfo {
                room,
                ..info.clone()
            };
            assert_eq!(
                TransferInfo::from_frames(&high.to_frames()),
                Ok(high.clone())
            );
            assert_eq!(
                TransferInfo::from_frames(&high.cancel_frames()[1..]),
                Ok(high.clone())
            );
            let reply = Reply::new(&high, 1, Some(TransferPoll::Success));
            assert_eq!(Reply::from_frames(&reply.to_frames()), Ok(reply));
        }
        assert!(TransferInfo::is_cancel(&info.cancel_frames()));
        assert_eq!(
            TransferInfo::from_frames(&info.cancel_frames()[1..]),
            Ok(info)
        );
    }
}
