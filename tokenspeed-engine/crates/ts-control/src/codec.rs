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

//! The byte layout of what the ranks exchange over the collective mesh: the
//! relayed frontend messages, a pipeline's shared forward results, the L3
//! reports, grammar failures, cache-op acknowledgments and expert
//! placements. Every rank runs the same build, so the layout is private to
//! it: fixed-width little-endian values, flags as one byte, and sequences
//! after their length as a `u64`.

use sha2::{Digest as _, Sha256};

/// Streaming byte sink backing [`SinkWriter`].
pub(crate) trait ByteSink {
    fn push_byte(&mut self, byte: u8);
    fn push_bytes(&mut self, bytes: &[u8]);
    fn reserve_bytes(&mut self, _additional: usize) {}
}

impl ByteSink for Vec<u8> {
    fn push_byte(&mut self, byte: u8) {
        self.push(byte);
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }

    fn reserve_bytes(&mut self, additional: usize) {
        self.reserve(additional);
    }
}

/// Zero-heap-allocation buffered SHA-256 sink so digest computation shares the
/// exact same canonical serialization code as [`Writer`].
pub(crate) struct Sha256Sink {
    hasher: Sha256,
    buf: [u8; 4096],
    len: usize,
}

impl Default for Sha256Sink {
    fn default() -> Self {
        Self {
            hasher: Sha256::new(),
            buf: [0u8; 4096],
            len: 0,
        }
    }
}

impl Sha256Sink {
    fn flush(&mut self) {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
    }

    fn finish(mut self) -> [u8; 32] {
        self.flush();
        self.hasher.finalize().into()
    }
}

impl ByteSink for Sha256Sink {
    fn push_byte(&mut self, byte: u8) {
        if self.len == self.buf.len() {
            self.flush();
        }
        self.buf[self.len] = byte;
        self.len += 1;
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        if bytes.len() <= self.buf.len() - self.len {
            self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
            return;
        }
        self.flush();
        if bytes.len() >= self.buf.len() {
            self.hasher.update(bytes);
        } else {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.len = bytes.len();
        }
    }
}

/// Builds a payload into any [`ByteSink`].
#[derive(Debug, Default)]
pub(crate) struct SinkWriter<S>(S);

/// Builds an in-memory payload.
pub(crate) type Writer = SinkWriter<Vec<u8>>;

/// Computes the canonical SHA-256 digest without allocating a frame buffer.
pub(crate) type Sha256Writer = SinkWriter<Sha256Sink>;

impl Writer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.0
    }
}

impl Sha256Writer {
    pub(crate) fn new_sha256() -> Self {
        Self::default()
    }

    pub(crate) fn finish_sha256(self) -> [u8; 32] {
        self.0.finish()
    }
}

impl<S: ByteSink> SinkWriter<S> {
    pub(crate) fn u8(&mut self, value: u8) {
        self.0.push_byte(value);
    }

    pub(crate) fn fixed(&mut self, value: &[u8]) {
        self.0.push_bytes(value);
    }

    pub(crate) fn flag(&mut self, value: bool) {
        self.0.push_byte(u8::from(value));
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.0.push_bytes(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.0.push_bytes(&value.to_le_bytes());
    }

    pub(crate) fn i64(&mut self, value: i64) {
        self.0.push_bytes(&value.to_le_bytes());
    }

    /// A sequence's length.
    pub(crate) fn count(&mut self, count: usize) {
        self.u64(count as u64);
    }

    /// Bytes, after their length.
    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
        self.count(bytes.len());
        self.0.push_bytes(bytes);
    }

    pub(crate) fn i32s(&mut self, values: &[i32]) {
        self.count(values.len());
        self.0.reserve_bytes(values.len().saturating_mul(4));
        for value in values {
            self.0.push_bytes(&value.to_le_bytes());
        }
    }

    pub(crate) fn f64s(&mut self, values: &[f64]) {
        self.count(values.len());
        self.0.reserve_bytes(values.len().saturating_mul(8));
        for value in values {
            self.0.push_bytes(&value.to_le_bytes());
        }
    }

    pub(crate) fn flags(&mut self, values: &[bool]) {
        self.count(values.len());
        self.0.reserve_bytes(values.len());
        for &value in values {
            self.0.push_byte(u8::from(value));
        }
    }

    /// `value` behind a presence flag.
    pub(crate) fn option<T>(&mut self, value: Option<T>, write: impl FnOnce(&mut Self, T)) {
        self.flag(value.is_some());
        if let Some(value) = value {
            write(self, value);
        }
    }
}

/// Reads what a [`Writer`] built. A read past the end, or of a value no
/// writer produces, is `None`.
pub(crate) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    pub(crate) fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        Some(self.array::<1>()?[0])
    }

    pub(crate) fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    pub(crate) fn i64(&mut self) -> Option<i64> {
        self.array().map(i64::from_le_bytes)
    }

    /// A sequence's length.
    pub(crate) fn count(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }

    /// Bytes after their length.
    pub(crate) fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = self.count()?;
        self.take(len)
    }

    pub(crate) fn i32s(&mut self) -> Option<Vec<i32>> {
        let len = self.count()?;
        let raw = self.take(len.checked_mul(4)?)?;
        Some(
            raw.chunks_exact(4)
                .map(|chunk| i32::from_le_bytes(chunk.try_into().expect("four bytes")))
                .collect(),
        )
    }

    pub(crate) fn f64s(&mut self) -> Option<Vec<f64>> {
        let len = self.count()?;
        let raw = self.take(len.checked_mul(8)?)?;
        Some(
            raw.chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight bytes")))
                .collect(),
        )
    }

    pub(crate) fn flags(&mut self) -> Option<Vec<bool>> {
        let len = self.count()?;
        self.take(len)?
            .iter()
            .map(|&byte| match byte {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            })
            .collect()
    }

    /// A value behind a presence flag.
    pub(crate) fn option<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<Option<T>> {
        match self.flag()? {
            false => Some(None),
            true => read(self).map(Some),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn remaining(&self) -> usize {
        self.0.len()
    }

    /// `value`, if nothing is left to read.
    pub(crate) fn finish<T>(self, value: T) -> Option<T> {
        self.0.is_empty().then_some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_round_trip_and_a_cut_payload_does_not_read() {
        let mut out = Writer::new();
        out.u8(7);
        out.flag(true);
        out.u32(u32::MAX);
        out.u64(1 << 40);
        out.i64(-5);
        out.bytes(b"abc");
        out.i32s(&[-1, 2]);
        out.f64s(&[0.5]);
        out.flags(&[true, false]);
        out.option(Some(3_i64), Writer::i64);
        out.option(None::<i64>, Writer::i64);
        let bytes = out.finish();

        let read = |bytes: &[u8]| {
            let mut reader = Reader::new(bytes);
            let values = (
                reader.u8()?,
                reader.flag()?,
                reader.u32()?,
                reader.u64()?,
                reader.i64()?,
                reader.bytes()?.to_vec(),
                reader.i32s()?,
                reader.f64s()?,
                reader.flags()?,
                reader.option(Reader::i64)?,
                reader.option(Reader::i64)?,
            );
            reader.finish(values)
        };
        assert_eq!(
            read(&bytes),
            Some((
                7,
                true,
                u32::MAX,
                1 << 40,
                -5,
                b"abc".to_vec(),
                vec![-1, 2],
                vec![0.5],
                vec![true, false],
                Some(3),
                None
            ))
        );
        assert_eq!(read(&bytes[..bytes.len() - 1]), None);
        // Trailing bytes are no payload either.
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(read(&longer), None);
    }

    #[test]
    fn a_length_past_the_payload_or_a_bad_flag_does_not_read() {
        let mut out = Writer::new();
        out.count(usize::MAX);
        assert_eq!(Reader::new(&out.finish()).i32s(), None);
        assert_eq!(Reader::new(&[2]).flag(), None);
        let mut out = Writer::new();
        out.count(1);
        out.u8(2);
        assert_eq!(Reader::new(&out.finish()).flags(), None);
    }

    #[test]
    fn sha256_sink_matches_writer_across_buffer_boundaries() {
        let cases: &[&[&[u8]]] = &[
            // Exact 4096-byte fill followed by single byte push_byte flush.
            &[&[0x11; 4096], &[0x22]],
            // Partial fill + exact complement to 4096 + single byte.
            &[&[0x33; 100], &[0x44; 3996], &[0x55]],
            // Direct passthrough of >= 4096 chunk on empty and non-empty buffer.
            &[&[0x66; 4096]],
            &[&[0x77; 17], &[0x88; 4096], &[0x99; 5000], &[0xAA; 13]],
            // Exact fill then another >= 4096 chunk.
            &[&[0xAB; 4095], &[0xCD], &[0xEF; 4097]],
        ];
        for chunks in cases {
            let mut w = Writer::new();
            let mut s = Sha256Writer::new_sha256();
            for chunk in *chunks {
                if chunk.len() == 1 {
                    w.u8(chunk[0]);
                    s.u8(chunk[0]);
                } else {
                    w.fixed(chunk);
                    s.fixed(chunk);
                }
            }
            let expected: [u8; 32] = Sha256::digest(w.finish()).into();
            assert_eq!(s.finish_sha256(), expected);
        }
    }
}
