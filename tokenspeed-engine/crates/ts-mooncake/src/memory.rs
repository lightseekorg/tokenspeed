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

//! Owned page-aligned CPU staging for native memory registration.

use std::{
    alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout},
    ops::{Deref, DerefMut},
    ptr::NonNull,
};

/// A zeroed CPU buffer aligned for both 4 KiB and 64 KiB Host pages.
/// Keep it alive until native registration and all I/O have retired.
pub struct AlignedBuffer {
    base: NonNull<u8>,
    layout: Layout,
}

// SAFETY: this owns plain CPU bytes; mutable access requires an exclusive borrow.
unsafe impl Send for AlignedBuffer {}
// SAFETY: shared access exposes only an immutable byte slice or its address.
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocate `size` nonzero bytes, all initialized to zero.
    pub fn zeroed(size: usize) -> Self {
        assert!(size > 0, "an empty registration buffer");
        let layout = Layout::from_size_align(size, 65536).expect("registration buffer size");
        // SAFETY: the checked nonempty layout belongs to this allocation.
        let pointer = unsafe { alloc_zeroed(layout) };
        let base = NonNull::new(pointer).unwrap_or_else(|| handle_alloc_error(layout));
        Self { base, layout }
    }
}
impl Deref for AlignedBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: the allocation is initialized and held by self.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.layout.size()) }
    }
}
impl DerefMut for AlignedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: the exclusive borrow grants access to all owned bytes.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.layout.size()) }
    }
}
impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: base was allocated with exactly this layout and is owned once.
        unsafe { dealloc(self.base.as_ptr(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::AlignedBuffer;
    #[test]
    fn zeroed_staging_keeps_alignment_and_contents_across_threads() {
        let mut buffer = AlignedBuffer::zeroed(512 * 1024);
        assert_eq!(buffer.as_ptr() as usize % 65536, 0);
        assert!(buffer.iter().all(|&byte| byte == 0));
        buffer[0] = 7;
        buffer[512 * 1024 - 1] = 9;
        std::thread::spawn(move || {
            assert_eq!(buffer[0], 7);
            assert_eq!(buffer[buffer.len() - 1], 9);
        })
        .join()
        .unwrap();
    }
}
