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

//! One prefill and two decode peers, using the synchronous native CPU
//! transport fixture. The target owns a different slot and different pages.

use ts_pd::ready::{HandoffId, WriteCapacity};

fn handoff(claim: &str) -> HandoffId {
    HandoffId {
        rid: "request".into(),
        request_generation: 1,
        landing_id: "source".into(),
        residency_id: 1,
        ready_generation: 1,
        claim_id: claim.into(),
        executor_id: "target".into(),
        reservation_id: 2,
    }
}

#[test]
fn configured_writer_capacity_counts_unsubmitted_reservations_and_releases_on_drop() {
    let capacity = WriteCapacity::new(2);
    let first = capacity.reserve(&handoff("first")).unwrap();
    let second = capacity.reserve(&handoff("second")).unwrap();
    assert_eq!(capacity.status(), (2, 2));
    assert_eq!(
        capacity.reserve(&handoff("third")).unwrap_err(),
        "Decode Ready writer limit"
    );
    drop(first);
    let third = capacity.reserve(&handoff("third")).unwrap();
    assert_eq!(capacity.status(), (2, 2));
    drop(second);
    drop(third);
    assert_eq!(capacity.status(), (2, 0));
}

#[test]
fn unwinding_before_native_submission_returns_the_reserved_task() {
    let capacity = WriteCapacity::new(1);
    let worker_capacity = capacity.clone();
    let result = std::thread::spawn(move || {
        let _permit = worker_capacity.reserve(&handoff("unsubmitted")).unwrap();
        panic!("owned fixture failure before submission");
    })
    .join();
    assert!(result.is_err());
    assert_eq!(capacity.status(), (1, 0));
    let retry = capacity.reserve(&handoff("retry")).unwrap();
    assert_eq!(capacity.status(), (1, 1));
    drop(retry);
    assert_eq!(capacity.status(), (1, 0));
}
