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

use std::{io, time::Duration};

use bytes::{Bytes, BytesMut};
use tokio::io::AsyncWriteExt;

use super::{check_ready, read_body, Connection, ReceiveLimits, Receiver, SocketType};

fn limits() -> ReceiveLimits {
    ReceiveLimits {
        max_frame_bytes: 512,
        max_message_bytes: 1024,
        max_frames: 8,
    }
}

fn long_header(flags: u8, length: u64) -> Vec<u8> {
    let mut bytes = vec![flags];
    bytes.extend_from_slice(&length.to_be_bytes());
    bytes
}

async fn error(receiver: &mut Receiver, bytes: &[u8]) -> io::Error {
    match receiver.read_frame(&mut &bytes[..]).await {
        Err(error) => error,
        Ok(_) => panic!("expected a protocol error"),
    }
}

#[tokio::test]
async fn payload_at_a_frame_boundary_is_rejected_before_allocation() {
    for bytes in [&b"CancelAck"[..], &b"\x01\x00CancelAck"[..]] {
        let mut receiver = Receiver::new(limits());
        let mut source = bytes;
        if bytes[0] == 0x01 {
            assert!(receiver
                .read_frame(&mut source)
                .await
                .unwrap()
                .unwrap()
                .body
                .is_empty());
        }
        let rejected = error(&mut receiver, source).await;
        assert_eq!(rejected.kind(), io::ErrorKind::InvalidData);
        assert!(rejected.to_string().contains("0x43"));
    }
}

#[tokio::test]
async fn reserved_flags_and_multipart_commands_are_rejected_without_a_length() {
    for flags in [0x08, 0x80, 0xff, 0x05, 0x07] {
        let rejected = error(&mut Receiver::new(limits()), &[flags]).await;
        assert_eq!(rejected.kind(), io::ErrorKind::InvalidData);
        assert!(rejected.to_string().contains("flags"));
    }
}

#[tokio::test]
async fn long_lengths_are_checked_before_narrowing_or_reading_the_body() {
    for length in [
        513,
        u64::from(u32::MAX) + 1,
        u64::from_be_bytes(*b"ancelAck"),
        u64::MAX,
    ] {
        let rejected = error(&mut Receiver::new(limits()), &long_header(0x02, length)).await;
        assert_eq!(rejected.kind(), io::ErrorKind::InvalidData);
        assert!(rejected
            .to_string()
            .contains(&format!("frame bytes {length}")));
    }
}

#[tokio::test]
async fn short_frames_and_commands_obey_the_same_byte_budget() {
    for flags in [0x00, 0x04] {
        let mut receiver = Receiver::new(ReceiveLimits {
            max_frame_bytes: 8,
            ..limits()
        });
        let rejected = error(&mut receiver, &[flags, 9]).await;
        assert!(rejected.to_string().contains("frame bytes 9"));
    }
}

#[tokio::test]
async fn missing_body_bytes_are_not_preallocated() {
    let (mut writer, mut reader) = tokio::io::duplex(32);
    let mut body = BytesMut::new();
    assert!(tokio::time::timeout(
        Duration::from_millis(1),
        read_body(&mut reader, 64 << 20, &mut body)
    )
    .await
    .is_err());
    assert_eq!(body.capacity(), 0);
    writer.write_all(b"abc").await.unwrap();
    assert!(tokio::time::timeout(
        Duration::from_millis(1),
        read_body(&mut reader, 64 << 20, &mut body)
    )
    .await
    .is_err());
    assert_eq!(&body[..], b"abc");
    assert!(body.capacity() <= 8192);
}

#[tokio::test]
async fn multipart_budget_is_checked_before_the_next_body_arrives() {
    let mut receiver = Receiver::new(ReceiveLimits {
        max_frame_bytes: 8,
        max_message_bytes: 10,
        max_frames: 8,
    });
    let mut bytes = &b"\x01\x08abcdefgh\x00\x03"[..];
    receiver.read_frame(&mut bytes).await.unwrap().unwrap();
    let rejected = error(&mut receiver, bytes).await;
    assert!(rejected.to_string().contains("multipart bytes 11"));
}

#[tokio::test]
async fn empty_frames_cannot_bypass_the_multipart_budget() {
    let mut receiver = Receiver::new(ReceiveLimits {
        max_frames: 2,
        ..limits()
    });
    let mut bytes = &b"\x01\x00\x01\x00\x00\x00"[..];
    for _ in 0..2 {
        receiver.read_frame(&mut bytes).await.unwrap().unwrap();
    }
    assert!(error(&mut receiver, bytes)
        .await
        .to_string()
        .contains("multipart frames 3"));
}

#[tokio::test]
async fn budgets_reset_only_when_the_multipart_message_finishes() {
    let mut receiver = Receiver::new(ReceiveLimits {
        max_frame_bytes: 2,
        max_message_bytes: 2,
        max_frames: 2,
    });
    let mut bytes = &b"\x01\x02ab\x00\x00\x01\x02ab\x00\x00"[..];
    for _ in 0..2 {
        let first = receiver.read_frame(&mut bytes).await.unwrap().unwrap();
        assert_eq!(first.body, b"ab"[..]);
        assert!(first.more);
        let last = receiver.read_frame(&mut bytes).await.unwrap().unwrap();
        assert!(last.body.is_empty());
        assert!(!last.more);
    }
    assert!(receiver.read_frame(&mut bytes).await.unwrap().is_none());
}

#[tokio::test]
async fn a_command_does_not_reset_the_multipart_budget() {
    let mut receiver = Receiver::new(ReceiveLimits {
        max_message_bytes: 10,
        ..limits()
    });
    let mut bytes = &b"\x01\x08abcdefgh\x04\x06\x05READY\x00\x03"[..];
    receiver.read_frame(&mut bytes).await.unwrap().unwrap();
    assert!(
        receiver
            .read_frame(&mut bytes)
            .await
            .unwrap()
            .unwrap()
            .command
    );
    assert!(error(&mut receiver, bytes)
        .await
        .to_string()
        .contains("multipart bytes 11"));
}

#[tokio::test]
async fn short_and_long_frames_survive_every_split_and_bytewise_delivery() {
    let frames = [
        Bytes::from_static(b"CancelAck"),
        Bytes::from_static(b"123"),
        Bytes::new(),
        Bytes::from(vec![0x42; 256]),
    ];
    let mut wire = b"\x01\x09CancelAck\x01\x03123\x01\x00".to_vec();
    wire.extend_from_slice(&long_header(0x02, 256));
    wire.extend_from_slice(&frames[3]);
    // A finite duplex buffer also forces repeated pending polls inside a body.
    for split in 0..=wire.len() {
        let (mut writer, mut reader) = tokio::io::duplex(16);
        let mut receiver = Receiver::new(limits());
        let send = async {
            writer.write_all(&wire[..split]).await.unwrap();
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }
            for byte in &wire[split..] {
                writer.write_all(&[*byte]).await.unwrap();
                tokio::task::yield_now().await;
            }
            writer.shutdown().await.unwrap();
        };
        let receive = async {
            for (index, expected) in frames.iter().enumerate() {
                let frame = receiver.read_frame(&mut reader).await.unwrap().unwrap();
                assert_eq!(&frame.body, expected, "split {split}");
                assert_eq!(frame.more, index + 1 < frames.len());
            }
            assert!(receiver.read_frame(&mut reader).await.unwrap().is_none());
        };
        tokio::join!(send, receive);
    }
}

#[tokio::test]
async fn many_frames_do_not_recurse_on_the_receive_stack() {
    let count = 32768;
    let mut bytes = [0x01, 0x00].repeat(count);
    bytes[(count - 1) * 2] = 0x00;
    let mut source = &bytes[..];
    let mut receiver = Receiver::new(ReceiveLimits {
        max_frames: count,
        ..limits()
    });
    for _ in 0..count {
        assert!(receiver
            .read_frame(&mut source)
            .await
            .unwrap()
            .unwrap()
            .body
            .is_empty());
    }
    assert!(receiver.read_frame(&mut source).await.unwrap().is_none());
}

#[tokio::test]
async fn eof_is_clean_only_between_complete_messages() {
    for bytes in [
        &b"\x02\x00\x00"[..],
        &b"\x00\x05ab"[..],
        &b"\x00"[..],
        &b"\x00\x01"[..],
    ] {
        assert_eq!(
            error(&mut Receiver::new(limits()), bytes).await.kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
    let mut receiver = Receiver::new(limits());
    receiver
        .read_frame(&mut &b"\x01\x00"[..])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        error(&mut receiver, b"").await.kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[test]
fn ready_metadata_is_checked_without_trusting_nested_lengths() {
    let ready = b"\x05READY\x0bSocket-Type\x00\x00\x00\x04PUSH";
    check_ready(ready, SocketType::Push).unwrap();
    assert!(check_ready(ready, SocketType::Pull).is_err());
    for end in 0..ready.len() {
        assert!(check_ready(&ready[..end], SocketType::Push).is_err());
    }
    let mut huge_property = ready.to_vec();
    huge_property.extend_from_slice(b"\x01x\xff\xff\xff\xff");
    assert!(check_ready(&huge_property, SocketType::Push).is_err());
    let mut duplicate = ready.to_vec();
    duplicate.extend_from_slice(&ready[6..]);
    assert!(check_ready(&duplicate, SocketType::Push).is_err());
    let mut identity = ready.to_vec();
    identity.extend_from_slice(b"\x08Identity\x00\x00\x00\x03abc");
    check_ready(&identity, SocketType::Push).unwrap();
}

#[tokio::test]
async fn a_rejected_local_message_does_not_write_a_partial_frame() {
    let limits = ReceiveLimits {
        max_frame_bytes: 64,
        max_message_bytes: 8,
        max_frames: 2,
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
    let (sender, receiver) = tokio::join!(Connection::connect(&endpoint, limits), async {
        let (stream, _) = listener.accept().await.unwrap();
        Connection::handshake(stream, SocketType::Pull, limits).await
    });
    let mut sender = sender.unwrap();
    let mut receiver = receiver.unwrap();
    for frames in [
        vec![],
        vec![Bytes::new(); 3],
        vec![Bytes::from_static(b"123456789")],
    ] {
        assert!(sender.send(&frames).await.is_err());
    }
    let frames = vec![Bytes::from_static(b"ok"), Bytes::new()];
    sender.send(&frames).await.unwrap();
    assert_eq!(receiver.recv().await.unwrap().unwrap(), frames);
}

#[cfg(target_os = "linux")]
#[test]
fn accept_errors_preserve_peers_and_recover_listener() {
    use std::{fs::File, process::Command, process::Stdio, sync::mpsc, time::Instant};

    const CHILD: &str = "TS_PD_ACCEPT_EMFILE_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // The descriptor limit is process-wide. Lower it only in an isolated
        // copy of this test, leaving concurrent tests and their sockets alone.
        let mut child = Command::new("sh")
            .args(["-c", "ulimit -n 128 && exec \"$@\"", "ts-pd-accept-test"])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "net::zmtp::tests::accept_errors_preserve_peers_and_recover_listener",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!("accept recovery test stalled: {output:?}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    async fn exchange(
        peer: &mut Connection,
        received: &mpsc::Receiver<Vec<Bytes>>,
        body: &'static [u8],
    ) {
        let frames = vec![Bytes::from_static(body)];
        peer.send(&frames).await.unwrap();
        loop {
            match received.try_recv() {
                Ok(message) => {
                    assert_eq!(message, frames);
                    return;
                }
                Err(mpsc::TryRecvError::Empty) => tokio::task::yield_now().await,
                Err(error) => panic!("PD receive channel stopped: {error}"),
            }
        }
    }

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let endpoint = format!("tcp://{address}");
                let (incoming, received) = mpsc::channel();
                let serving = tokio::spawn(super::serve_dispatch(
                    listener,
                    std::sync::Arc::new(move |frames| incoming.send(frames).is_ok()),
                    limits(),
                    Duration::from_secs(2),
                ));
                let mut first = Connection::connect(&endpoint, limits()).await.unwrap();
                let mut second = Connection::connect(&endpoint, limits()).await.unwrap();
                exchange(&mut first, &received, b"first before EMFILE").await;
                exchange(&mut second, &received, b"second before EMFILE").await;

                // No await between queueing this connection and exhausting FDs:
                // serve on this single-thread runtime cannot accept it early.
                let queued = std::net::TcpStream::connect(address).unwrap();
                queued.set_nonblocking(true).unwrap();
                let queued = tokio::net::TcpStream::from_std(queued).unwrap();
                let mut occupied = Vec::new();
                loop {
                    match File::open("/dev/null") {
                        Ok(file) => occupied.push(file),
                        Err(error) => {
                            assert_eq!(error.raw_os_error(), Some(24), "expected EMFILE");
                            break;
                        }
                    }
                }
                // Leave accept failing across retries. A timer and both peers
                // must still make progress while descriptors remain exhausted.
                tokio::time::sleep(Duration::from_millis(250)).await;
                assert!(!serving.is_finished(), "accept error stopped the listener");
                exchange(&mut first, &received, b"first during EMFILE").await;
                exchange(&mut second, &received, b"second during EMFILE").await;
                drop(occupied);

                let mut queued = Connection::handshake(queued, SocketType::Push, limits())
                    .await
                    .unwrap();
                exchange(&mut queued, &received, b"queued during EMFILE").await;
                let mut fresh = Connection::connect(&endpoint, limits()).await.unwrap();
                exchange(&mut fresh, &received, b"connected after recovery").await;
                exchange(&mut first, &received, b"first after recovery").await;
                exchange(&mut second, &received, b"second after recovery").await;

                // Explicit cancellation still owns teardown of every peer.
                serving.abort();
                assert!(serving.await.unwrap_err().is_cancelled());
                for peer in [&mut first, &mut second, &mut queued, &mut fresh] {
                    assert!(peer.recv().await.unwrap().is_none());
                }
                assert!(matches!(
                    received.try_recv(),
                    Err(mpsc::TryRecvError::Disconnected)
                ));
            })
            .await
            .expect("listener and peers must progress through accept errors");
        });
}
