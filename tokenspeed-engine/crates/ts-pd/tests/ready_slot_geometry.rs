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

//! Bounded counts and overflow checks for existing native cache geometry.
use ts_pd::layout::{contract::GroupSpec, manifest::logical_slots};

fn history(rows: i64, stride: i64) -> GroupSpec {
    GroupSpec {
        group_id: "history".into(),
        attn_kind: "full_history".into(),
        rows_per_page: Some(rows),
        entry_stride_tokens: Some(stride),
        sliding_window_tokens: None,
        sink_tokens: 0,
        replayable: false,
        transfer_policy: Some("full_suffix".into()),
        shard_count: 1,
        checkpoint_granularity: None,
    }
}
#[test]
fn native_token_granularity_reports_overflow_instead_of_wrapping() {
    assert!(history(i64::MAX, 2).block_granularity().is_err());
}
#[test]
fn a_single_large_page_does_not_overflow_the_ceiling_bound() {
    assert_eq!(
        logical_slots(&history(i64::MAX, 1), 0, i64::MAX, false).unwrap(),
        vec![0]
    );
}
#[test]
fn token_bounds_crossing_int32_are_computed_in_int64() {
    assert_eq!(
        logical_slots(&history(1 << 30, 1), 0, i64::from(i32::MAX), false).unwrap(),
        vec![0, 1]
    );
}
