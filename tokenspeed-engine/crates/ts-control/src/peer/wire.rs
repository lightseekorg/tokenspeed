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

//! Prompt and registered member geometry encoding.
use crate::{
    codec::{Reader, Writer},
    peer::geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
};
use ts_scheduler::{PeerEventKind, PeerEventView, PeerLeaseView};

/// A lookup's prompt: its full-page chain hashes and tokens up to its bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    /// The full pages' chain hashes below `max_tokens`.
    pub prefix_hashes: Vec<String>,
    /// The tokens up to `max_tokens`.
    pub tokens: Vec<i32>,
    /// The bound.
    pub max_tokens: i32,
}

fn write_str(out: &mut Writer, value: &str) {
    out.bytes(value.as_bytes());
}

fn read_str(reader: &mut Reader<'_>) -> Option<String> {
    String::from_utf8(reader.bytes()?.to_vec()).ok()
}

impl RankGeometry {
    /// The geometry as a replica's members exchange it at startup.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Writer::new();
        write_geometry(&mut out, self);
        out.finish()
    }

    /// What [`RankGeometry::encode`] wrote; `None` if it does not decode.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut reader = Reader::new(bytes);
        let geometry = read_geometry(&mut reader)?;
        reader.finish(geometry)
    }
}

fn write_geometry(out: &mut Writer, geometry: &RankGeometry) {
    write_str(out, &geometry.session);
    out.count(geometry.device.len());
    for field in &geometry.device {
        out.u32(field.group_id);
        write_str(out, &field.field_id);
        out.u64(field.address);
        out.u64(field.page_stride);
        out.u64(field.bytes);
    }
    out.option(geometry.push.as_ref(), |out, endpoint| {
        out.bytes(endpoint.as_bytes())
    });
    out.option(geometry.host.as_ref(), |out, pool| {
        out.u64(pool.address);
        out.count(pool.groups.len());
        for group in &pool.groups {
            out.u64(group.parent_bytes);
            out.u64(group.packing);
            out.u64(group.block_bytes);
            out.count(group.field_offsets.len());
            for (field, offset) in &group.field_offsets {
                write_str(out, field);
                out.u64(*offset);
            }
        }
    });
}

fn read_geometry(reader: &mut Reader<'_>) -> Option<RankGeometry> {
    let session = read_str(reader)?;
    let fields = reader.count()?;
    let mut device = Vec::with_capacity(fields.min(1 << 16));
    for _ in 0..fields {
        device.push(DeviceField {
            group_id: reader.u32()?,
            field_id: read_str(reader)?,
            address: reader.u64()?,
            page_stride: reader.u64()?,
            bytes: reader.u64()?,
        });
    }
    let push = reader.option(read_str)?;
    let host = reader.option(|reader| {
        let address = reader.u64()?;
        let count = reader.count()?;
        let mut groups = Vec::with_capacity(count.min(1 << 10));
        for _ in 0..count {
            let parent_bytes = reader.u64()?;
            let packing = reader.u64()?;
            let block_bytes = reader.u64()?;
            let num_fields = reader.count()?;
            let mut field_offsets = Vec::with_capacity(num_fields.min(1 << 16));
            for _ in 0..num_fields {
                field_offsets.push((read_str(reader)?, reader.u64()?));
            }
            groups.push(HostGroup {
                parent_bytes,
                packing,
                block_bytes,
                field_offsets,
            });
        }
        Some(HostPool { address, groups })
    })?;
    Some(RankGeometry {
        session,
        device,
        host,
        push,
    })
}

impl Prompt {
    /// The scheduler's lookup event for `lease` over this prompt.
    pub fn lookup_event(&self, lease: &PeerLeaseView) -> PeerEventView {
        PeerEventView {
            kind: PeerEventKind::Lookup,
            lease: lease.clone(),
            prefix_hashes: self.prefix_hashes.clone(),
            tokens: self.tokens.clone(),
            max_tokens: self.max_tokens,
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
}
