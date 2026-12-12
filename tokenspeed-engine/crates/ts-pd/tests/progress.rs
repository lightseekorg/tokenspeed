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

//! The waits each side of a real pair keeps for the other restart at the
//! other's progress reports: a long queue is latency, a silent peer a
//! failure.

use std::{
    thread,
    time::{Duration, Instant},
};
use ts_collective::{Group, Mesh};
use ts_pd::{PdEvent, TransferPeer};

#[path = "../src/tests_support.rs"]
mod native;
mod support;
use support::*;

/// Poll each of `peers` for `span`; returns each one's events.
fn poll_for(
    peers: &mut [&mut dyn TransferPeer],
    mesh: &mut Mesh,
    group: &Group,
    span: Duration,
) -> Vec<Vec<PdEvent>> {
    let deadline = Instant::now() + span;
    let mut events = vec![Vec::new(); peers.len()];
    while Instant::now() < deadline {
        for (peer, seen) in peers.iter_mut().zip(&mut events) {
            seen.extend(peer.poll(mesh, group).unwrap());
        }
        thread::sleep(Duration::from_millis(5));
    }
    events
}

#[test]
fn a_computing_prefill_keeps_its_decode_waiting_for_kv_until_its_loop_stops() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair_with_waiting_timeout(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(60),
        Duration::from_millis(2500),
    );
    let (mut mesh, group) = single_rank();
    let rid = "long-prompt";
    pair.prefill.register(rid, &pair.bootstrap).unwrap();
    pair.decode.register(rid, &pair.bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    // The prompt queues and computes for twice the waiting timeout: both
    // loops run, the decode keeps waiting.
    let events = poll_for(
        &mut [&mut pair.prefill, &mut pair.decode],
        &mut mesh,
        &group,
        Duration::from_secs(5),
    );
    assert_eq!(events, [vec![], vec![]]);
    // The prefill loop stops: the decode gives up one timeout later.
    let stopped = Instant::now();
    let events = poll_for(
        &mut [&mut pair.decode],
        &mut mesh,
        &group,
        Duration::from_secs(4),
    );
    assert!(events[0].contains(&PdEvent::Failed(rid.to_owned())));
    assert!(stopped.elapsed() >= Duration::from_millis(1500));
    // Its cancellation reaches the prefill, which retires the room.
    expect_cancelled(&mut pair.prefill, rid, &mut mesh, &group);
    assert!(destination.iter().all(|&byte| byte == 0));
}

#[test]
fn a_queued_decode_keeps_its_prefill_waiting_for_a_destination_until_its_loop_stops() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_millis(2500),
    );
    let (mut mesh, group) = single_rank();
    let rid = "queued";
    pair.prefill.register(rid, &pair.bootstrap).unwrap();
    pair.decode.register(rid, &pair.bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    // The decode node is full and admits nothing for twice the bootstrap
    // timeout: both loops run, the prefill keeps waiting.
    let events = poll_for(
        &mut [&mut pair.prefill, &mut pair.decode],
        &mut mesh,
        &group,
        Duration::from_secs(5),
    );
    assert_eq!(events, [vec![], vec![]]);
    // Admitted now, the request transfers as usual.
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.send(rid, 777, Vec::new()).unwrap();
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Succeeded(rid.to_owned())
    );
    assert!(matches!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::RemotePrefillDone(_)
    ));
    assert!(landed(&destination, &source));

    // A second request whose decode loop stops before admitting it: the
    // prefill gives up one timeout after the last report.
    let next = "abandoned";
    let bootstrap = ts_pd::BootstrapInfo {
        room: 4343,
        ..pair.bootstrap.clone()
    };
    pair.prefill.register(next, &bootstrap).unwrap();
    pair.decode.register(next, &bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(next.to_owned())
    );
    poll_for(
        &mut [&mut pair.prefill, &mut pair.decode],
        &mut mesh,
        &group,
        Duration::from_millis(1500),
    );
    let stopped = Instant::now();
    expect_cancelled(&mut pair.prefill, next, &mut mesh, &group);
    assert!(stopped.elapsed() >= Duration::from_millis(1500));
}

#[test]
fn a_transfer_whose_write_does_not_return_is_not_reported_and_its_decode_gives_up() {
    let library = native::NativeLibrary::new();
    let source = pattern();
    let destination = vec![0u8; BYTES];
    let mut pair = pair_with_waiting_timeout(
        library.path().to_path_buf(),
        &source,
        &destination,
        Duration::from_secs(60),
        Duration::from_millis(2500),
    );
    let (mut mesh, group) = single_rank();
    let rid = "stuck-write";
    pair.prefill.register(rid, &pair.bootstrap).unwrap();
    pair.decode.register(rid, &pair.bootstrap).unwrap();
    assert_eq!(
        next_event(&mut pair.decode, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    pair.admit(rid);
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Bootstrapped(rid.to_owned())
    );
    // The prompt is computed and its first write never returns: both loops
    // run, but the transfer makes no progress, so the decode's wait for the
    // KV runs out.
    library.block_writes();
    pair.send(rid, 17, Vec::new()).unwrap();
    assert!(library.wait_write_entered(Duration::from_secs(5)));
    let sent = Instant::now();
    let events = poll_for(
        &mut [&mut pair.prefill, &mut pair.decode],
        &mut mesh,
        &group,
        Duration::from_secs(5),
    );
    assert!(events[1].contains(&PdEvent::Failed(rid.to_owned())));
    assert!(sent.elapsed() >= Duration::from_millis(2500));
    // The decode's cancellation failed the prefill's room; it retires once
    // the write returns.
    assert_eq!(events[0], [PdEvent::Failed(rid.to_owned())]);
    library.release_writes();
    assert_eq!(
        next_event(&mut pair.prefill, &mut mesh, &group),
        PdEvent::Stopped(rid.to_owned())
    );
}
