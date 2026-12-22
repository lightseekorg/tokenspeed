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

//! Fixed slots of a lifetime-registered buffer, leased one per transfer.
//!
//! A slot is reused only once nothing may still write it: a landed slot
//! returns after its rows are copied out; a failed slot remains leased until
//! the receiver observes a remote retirement fence. Elapsed time is no fence.

/// The slots of one buffer.
#[derive(Debug)]
pub struct SlotPool {
    slot_bytes: u64,
    free: Vec<usize>,
}

/// A transfer larger than a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Oversized {
    /// The bytes asked for.
    pub bytes: u64,
    /// A slot's bytes.
    pub slot_bytes: u64,
}

impl SlotPool {
    /// `slots` slots of `slot_bytes` each, all free.
    pub fn new(slots: usize, slot_bytes: u64) -> Self {
        Self {
            slot_bytes,
            // Popped from the back: the lowest slots go first.
            free: (0..slots).rev().collect(),
        }
    }

    /// A slot's bytes.
    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    /// A free slot for `bytes`, `None` while every slot is taken, or the
    /// refusal of a transfer no slot can hold.
    pub fn lease(&mut self, bytes: u64) -> Result<Option<usize>, Oversized> {
        if bytes > self.slot_bytes {
            return Err(Oversized {
                bytes,
                slot_bytes: self.slot_bytes,
            });
        }
        Ok(self.free.pop())
    }

    /// `slot`'s rows were copied out: it takes a new transfer.
    pub fn release(&mut self, slot: usize) {
        self.free.push(slot);
    }

    /// Free slots now.
    pub fn free(&self) -> usize {
        self.free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_remain_leased_until_explicitly_released() {
        let mut pool = SlotPool::new(2, 100);
        assert_eq!(
            pool.lease(101),
            Err(Oversized {
                bytes: 101,
                slot_bytes: 100
            })
        );
        assert_eq!(pool.lease(100), Ok(Some(0)));
        assert_eq!(pool.lease(1), Ok(Some(1)));
        // Exhausted: the transfer waits for a slot.
        assert_eq!(pool.lease(1), Ok(None));
        pool.release(1);
        assert_eq!(pool.lease(1), Ok(Some(1)));
        // Failure or elapsed time never returns a slot; the caller must
        // establish that every possible writer has retired.
        assert_eq!(pool.lease(1), Ok(None));
        pool.release(0);
        assert_eq!(pool.lease(1), Ok(Some(0)));
    }
}
