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

//! Bounds shared by the peer transfer endpoints.

use std::time::Duration;

/// Maximum rows (or slice descriptors) in one native transfer or push frame.
pub const MAX_WINDOW_ROWS: usize = 4096;
/// Conservative minimum streaming throughput used to size transfer budgets.
pub const MIN_PEER_BYTES_PER_SEC: u64 = 256 * 1024 * 1024;

/// Preserve higher caller budgets and give large transfers time to move.
pub fn transfer_timeout(total_bytes: u64, caller_budget: Duration) -> Duration {
    let seconds = total_bytes.div_ceil(MIN_PEER_BYTES_PER_SEC);
    caller_budget.max(Duration::from_secs(2).saturating_add(Duration::from_secs(seconds)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_context_budgets_scale_past_four_gib() {
        let sizes = [1024u64, 2048, 8192].map(|pages| pages.checked_mul(768 * 1024).unwrap());
        assert_eq!(sizes[2], 6_442_450_944);
        assert_eq!(
            sizes.map(|bytes| transfer_timeout(bytes, Duration::ZERO).as_secs()),
            [5, 8, 26]
        );
        assert_eq!(
            transfer_timeout(sizes[2], Duration::from_secs(40)).as_secs(),
            40
        );
        assert!((u64::MAX / 2).checked_mul(8192).is_none());
    }
}
