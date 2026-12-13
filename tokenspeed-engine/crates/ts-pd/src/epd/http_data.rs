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

//! Host-memory HTTP data plane for native RVQ, with the EPD control plane
//! still responsible for rank discovery, fanout, admission and cancellation.

use std::{
    collections::HashMap,
    io,
    net::{IpAddr, SocketAddr, TcpListener},
    sync::{Arc, Mutex, PoisonError},
    thread::{self, JoinHandle},
    time::Duration,
};

use bytes::{Bytes, BytesMut};
use http_body_util::{BodyExt, Empty};
use hyper::{
    body::Incoming,
    header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_TYPE, TRANSFER_ENCODING},
    server::conn::http1,
    service::service_fn,
    Method, Request, Response, StatusCode,
};
use hyper_util::rt::TokioIo;
use tokio::{
    sync::{oneshot, Semaphore},
    time::timeout,
};

pub(super) const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_CONNECTIONS: usize = 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

type Lease = (u64, u64);
type Reply = Response<Empty<Bytes>>;

struct Pending {
    size: usize,
    receiving: bool,
    body: Option<Bytes>,
}

/// The receiver's existing slot credits bound this map. HTTP delivery can
/// only complete a currently published lease, and never uses peer addresses.
#[derive(Default)]
pub(super) struct Inbox(Mutex<HashMap<Lease, Pending>>);

impl Inbox {
    pub(super) fn expect(&self, room: u64, generation: u64, size: usize) {
        assert!(size > 0 && size <= MAX_BODY_BYTES);
        let previous = self.0.lock().unwrap().insert(
            (room, generation),
            Pending {
                size,
                receiving: false,
                body: None,
            },
        );
        assert!(
            previous.is_none(),
            "an HTTP receive lease was published twice"
        );
    }

    pub(super) fn take(&self, room: u64, generation: u64) -> Option<Bytes> {
        self.0
            .lock()
            .unwrap()
            .remove(&(room, generation))
            .and_then(|pending| pending.body)
    }

    fn claim(&self, key: Lease, size: usize) -> Option<Claim<'_>> {
        let mut pending = self.0.lock().unwrap();
        let entry = pending.get_mut(&key)?;
        if entry.receiving || entry.body.is_some() || entry.size != size {
            return None;
        }
        entry.receiving = true;
        Some(Claim { inbox: self, key })
    }
}

/// Only one body may consume memory against each published lease.
struct Claim<'a> {
    inbox: &'a Inbox,
    key: Lease,
}

impl Claim<'_> {
    fn commit(&self, body: Bytes) -> bool {
        let mut pending = self.inbox.0.lock().unwrap();
        let Some(entry) = pending.get_mut(&self.key) else {
            return false;
        };
        if entry.body.is_some() || entry.size != body.len() {
            return false;
        }
        entry.body = Some(body);
        true
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        // A claim may drop while its handler unwinds: take the lock even if
        // poisoned, since a second panic would abort the process.
        let mut pending = self.inbox.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = pending.get_mut(&self.key) {
            entry.receiving = false;
        }
    }
}

fn reply(status: StatusCode) -> Reply {
    let mut response = Response::new(Empty::new());
    *response.status_mut() = status;
    response
}

async fn receive(request: Request<Incoming>, inbox: &Inbox, authorization: &str) -> Reply {
    if request.method() != Method::PUT {
        return reply(StatusCode::METHOD_NOT_ALLOWED);
    }
    if request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        != Some(authorization)
    {
        return reply(StatusCode::UNAUTHORIZED);
    }
    let Some((room, generation)) = request
        .uri()
        .path()
        .strip_prefix("/v1/rvq/")
        .and_then(|path| path.split_once('/'))
        .and_then(|(room, generation)| Some((room.parse().ok()?, generation.parse().ok()?)))
    else {
        return reply(StatusCode::NOT_FOUND);
    };
    let headers = request.headers();
    if headers.contains_key(TRANSFER_ENCODING)
        || headers
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            != Some("application/octet-stream")
    {
        return reply(StatusCode::BAD_REQUEST);
    }
    let Some(size) = headers
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|size| size.parse::<usize>().ok())
        .filter(|size| *size > 0 && *size <= MAX_BODY_BYTES)
    else {
        return reply(StatusCode::PAYLOAD_TOO_LARGE);
    };
    let Some(claim) = inbox.claim((room, generation), size) else {
        return reply(StatusCode::CONFLICT);
    };

    let mut incoming = request.into_body();
    let payload = timeout(REQUEST_TIMEOUT, async {
        let mut body = BytesMut::with_capacity(size);
        while let Some(frame) = incoming.frame().await {
            let data = frame.ok()?.into_data().ok()?;
            if data.len() > size - body.len() {
                return None;
            }
            body.extend_from_slice(&data);
        }
        (body.len() == size).then(|| body.freeze())
    })
    .await;

    match payload {
        Err(_) => reply(StatusCode::REQUEST_TIMEOUT),
        Ok(None) => reply(StatusCode::BAD_REQUEST),
        Ok(Some(body)) => reply(if claim.commit(body) {
            StatusCode::NO_CONTENT
        } else {
            StatusCode::CONFLICT
        }),
    }
}

pub(super) struct Listener {
    pub(super) port: u16,
    pub(super) inbox: Arc<Inbox>,
    shutdown: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Listener {
    pub(super) fn start(host: &str, receiver_id: &str) -> io::Result<Self> {
        let local_ip = host
            .parse::<IpAddr>()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let listener = TcpListener::bind(SocketAddr::new(local_ip, 0))?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let listener = {
            let _guard = runtime.enter();
            tokio::net::TcpListener::from_std(listener)?
        };
        let (shutdown, mut stopping) = oneshot::channel();
        let inbox = Arc::new(Inbox::default());
        let shared = inbox.clone();
        let authorization: Arc<str> = format!("Bearer {receiver_id}").into();
        let thread = thread::Builder::new()
            .name("ts-epd-rvq-http".into())
            .spawn(move || {
                runtime.block_on(async move {
                    let capacity = Arc::new(Semaphore::new(MAX_CONNECTIONS));
                    loop {
                        let accepted = tokio::select! {
                            _ = &mut stopping => break,
                            accepted = listener.accept() => accepted,
                        };
                        let Ok((stream, _)) = accepted else {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                            continue;
                        };
                        let Ok(permit) = capacity.clone().try_acquire_owned() else {
                            tracing::warn!(
                                port,
                                max_connections = MAX_CONNECTIONS,
                                "EPD RVQ HTTP listener rejected connection at capacity"
                            );
                            continue;
                        };
                        let _ = stream.set_nodelay(true);
                        let (inbox, authorization) = (shared.clone(), authorization.clone());
                        tokio::spawn(async move {
                            let _permit = permit;
                            let service = service_fn(move |request| {
                                let (inbox, auth) = (inbox.clone(), authorization.clone());
                                async move {
                                    Ok::<_, std::convert::Infallible>(
                                        receive(request, &inbox, &auth).await,
                                    )
                                }
                            });
                            let connection = http1::Builder::new()
                                .timer(hyper_util::rt::TokioTimer::new())
                                .header_read_timeout(REQUEST_TIMEOUT)
                                .max_buf_size(16 * 1024)
                                .serve_connection(TokioIo::new(stream), service);
                            let _ = connection.await;
                        });
                    }
                })
            })?;
        Ok(Self {
            port,
            inbox,
            shutdown: Some(shutdown),
            thread: Some(thread),
        })
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if let Some(signal) = self.shutdown.take() {
            let _ = signal.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(super) fn client(transfer_workers: usize) -> ureq::Agent {
    let per_host = transfer_workers.max(4);
    let total_idle = per_host.saturating_mul(512).max(2048);
    ureq::AgentBuilder::new()
        .timeout(REQUEST_TIMEOUT)
        .try_proxy_from_env(false)
        .redirects(0)
        .max_idle_connections(total_idle)
        .max_idle_connections_per_host(per_host)
        .build()
}

fn is_retryable_transport(error: &ureq::Transport) -> bool {
    let Some(io_err) =
        std::error::Error::source(error).and_then(|source| source.downcast_ref::<io::Error>())
    else {
        return false;
    };
    matches!(
        io_err.kind(),
        io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
    )
}

pub(super) fn send(
    agent: &ureq::Agent,
    target: SocketAddr,
    receiver_id: &str,
    room: u64,
    generation: u64,
    body: &[u8],
) -> Result<(), String> {
    let url = format!("http://{target}/v1/rvq/{room}/{generation}");
    let auth = format!("Bearer {receiver_id}");
    let mut attempt = 0;
    let response = loop {
        attempt += 1;
        let result = agent
            .put(&url)
            .set("Content-Type", "application/octet-stream")
            .set("Authorization", &auth)
            .send_bytes(body);
        match result {
            Ok(response) => break response,
            // A half-closed keep-alive socket can fail before any status is read;
            // retrying once on disconnect (not timeout) is safe because each
            // (room, generation) lease commits at most once.
            Err(ureq::Error::Transport(ref error))
                if attempt == 1 && is_retryable_transport(error) =>
            {
                continue;
            }
            Err(ureq::Error::Status(status, _)) => {
                return Err(format!("RVQ HTTP receive refused with {status}"));
            }
            Err(ureq::Error::Transport(error)) => return Err(error.to_string()),
        }
    };
    if response.status() != 204 {
        return Err(format!(
            "RVQ HTTP unexpected response {}",
            response.status()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        bootstrap::{BootstrapServer, Registry},
        control::{EmbeddingChunk, EmbeddingItem, EmbeddingReceiver, EmbeddingSender, Readiness},
        epd::{
            receiver::{PoolRegion, Receiver, ReceiverConfig},
            sender::{Sender, SenderConfig},
        },
        PeerConfig,
    };
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpStream,
        time::Instant,
    };

    #[test]
    fn a_claim_releases_its_lease_from_a_poisoned_inbox() {
        let inbox = Inbox::default();
        inbox.expect(10, 2, 4);
        let claim = inbox.claim((10, 2), 4).unwrap();
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _pending = inbox.0.lock().unwrap();
            panic!("poison the inbox");
        }));
        assert!(poisoned.is_err() && inbox.0.is_poisoned());
        drop(claim);
        let pending = inbox.0.lock().unwrap_or_else(PoisonError::into_inner);
        assert!(!pending[&(10, 2)].receiving);
    }

    #[test]
    fn http_body_requires_a_live_lease_matching_receiver_and_length() {
        let server = Listener::start("127.0.0.1", "receiver").unwrap();
        let target = SocketAddr::from(([127, 0, 0, 1], server.port));
        let agent = client(4);
        server.inbox.expect(10, 2, 4);
        assert!(send(&agent, target, "other", 10, 2, b"1234").is_err());
        assert!(send(&agent, target, "receiver", 10, 1, b"1234").is_err());
        assert!(send(&agent, target, "receiver", 10, 2, b"12").is_err());
        send(&agent, target, "receiver", 10, 2, &[0, 255, 6, 7]).unwrap();
        assert!(send(&agent, target, "receiver", 10, 2, b"1234").is_err());
        assert_eq!(
            server.inbox.take(10, 2),
            Some(Bytes::from_static(&[0, 255, 6, 7]))
        );
        server.inbox.expect(10, 3, 4);
        assert_eq!(server.inbox.take(10, 3), None);
        assert!(send(&agent, target, "receiver", 10, 3, b"1234").is_err());
        server.inbox.expect(10, 4, 4);
        send(&agent, target, "receiver", 10, 4, b"5678").unwrap();
        assert_eq!(server.inbox.take(10, 4), Some(Bytes::from_static(b"5678")));
    }

    #[test]
    fn cancelled_body_cannot_commit_after_the_credit_is_reused() {
        let server = Listener::start("127.0.0.1", "receiver").unwrap();
        let target = SocketAddr::from(([127, 0, 0, 1], server.port));
        let agent = client(4);
        server.inbox.expect(10, 1, 4);

        let mut late = TcpStream::connect(target).unwrap();
        late.set_read_timeout(Some(REQUEST_TIMEOUT)).unwrap();
        late.write_all(
            b"PUT /v1/rvq/10/1 HTTP/1.1\r\nHost: localhost\r\n\
              Authorization: Bearer receiver\r\nContent-Type: application/octet-stream\r\n\
              Content-Length: 4\r\nConnection: close\r\n\r\nla",
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !server.inbox.0.lock().unwrap()[&(10, 1)].receiving {
            assert!(Instant::now() < deadline, "the partial body never arrived");
            thread::sleep(Duration::from_millis(2));
        }
        assert!(send(&agent, target, "receiver", 10, 1, b"copy").is_err());

        assert_eq!(server.inbox.take(10, 1), None);
        server.inbox.expect(10, 2, 4);
        send(&agent, target, "receiver", 10, 2, b"good").unwrap();
        late.write_all(b"te").unwrap();
        let mut status = String::new();
        BufReader::new(late).read_line(&mut status).unwrap();
        assert!(status.starts_with("HTTP/1.1 409 "), "{status}");
        assert_eq!(server.inbox.take(10, 2), Some(Bytes::from_static(b"good")));
    }

    #[test]
    fn one_receive_slot_serves_a_request_from_two_native_http_encoders() {
        let start_encoder = || {
            let bootstrap = BootstrapServer::start(0, Registry::Addresses).unwrap();
            let sender = Sender::start_http_rvq(
                SenderConfig {
                    peer: PeerConfig {
                        library: "/no-mooncake".into(),
                        local_ip: "127.0.0.1".into(),
                        protocol: String::new(),
                        ib_device: String::new(),
                        regions: Vec::new(),
                        engine_rank: 0,
                        metrics: None,
                    },
                    bootstrap_url: format!("http://127.0.0.1:{}/route", bootstrap.port()),
                    tp_size: 1,
                    bootstrap_timeout: Duration::from_secs(8),
                    transfer_workers: 2,
                },
                None,
            )
            .unwrap();
            (bootstrap, sender)
        };
        let mut encoders = [start_encoder(), start_encoder()];
        let mut receiver = Receiver::start_http_rvq(
            ReceiverConfig {
                tp_size: 1,
                tp_rank: 0,
                hidden: 8,
                num_deepstack: 0,
                dtype: "torch.int32".into(),
                element_size: 4,
                shard: false,
                pool: Some(PoolRegion {
                    base: 0,
                    slot_bytes: 128,
                    slots: 1,
                }),
                deepstack_pool: None,
                timeout: Duration::from_secs(8),
            },
            "127.0.0.1".into(),
        )
        .unwrap();
        let items: Vec<_> = encoders
            .iter_mut()
            .enumerate()
            .map(|(index, (bootstrap, sender))| {
                let room = 30 + index as u64;
                assert!(sender.begin(room));
                EmbeddingItem {
                    index,
                    host: "127.0.0.1".into(),
                    port: bootstrap.port(),
                    room,
                    rows: 4,
                }
            })
            .collect();
        receiver.stage("images", &items);
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut sent = [false, false];
        let mut delivered = [false, false];
        loop {
            for (item, (_, sender)) in items.iter().zip(encoders.iter_mut()) {
                if !sent[item.index] && sender.readiness(item.room) == Readiness::Ready {
                    sender.send(EmbeddingChunk {
                        room: item.room,
                        source: 0,
                        rows: 4,
                        hidden: 8,
                        dtype: "torch.int32".into(),
                        nbytes: 128,
                        deepstack_source: 0,
                        deepstack_width: 0,
                        deepstack_nbytes: 0,
                        rvq_bytes: Some(Bytes::from(vec![item.index as u8 + 1; 128])),
                    });
                    sent[item.index] = true;
                }
            }
            let received = receiver.poll();
            for entry in received
                .landed
                .into_iter()
                .flat_map(|request| request.items)
            {
                assert!(!delivered[entry.index]);
                assert_eq!(entry.rvq_bytes.unwrap(), vec![entry.index as u8 + 1; 128]);
                assert_eq!(entry.slot, Some(0));
                delivered[entry.index] = true;
                receiver.release(&[0]);
            }
            assert_ne!(received.codes, [0], "{:?}", received.failures);
            if received.codes == [2] {
                receiver.settle(&[2]);
                break;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(delivered, [true, true]);
        assert!(!receiver.awaiting_release());
    }

    #[test]
    fn retries_once_after_closed_connection_but_not_on_http_status() {
        use std::io::Read;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            // Attempt 1: immediately close socket to simulate stale keep-alive EOF.
            let (first, _) = listener.accept().unwrap();
            drop(first);

            // Attempt 2: read request and reply 204 No Content.
            let (mut second, _) = listener.accept().unwrap();
            let mut buf = [0u8; 512];
            let _ = second.read(&mut buf);
            second
                .write_all(
                    b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .unwrap();

            // Attempt 3: reply 409 Conflict; client must not retry HTTP status errors.
            let (mut third, _) = listener.accept().unwrap();
            let _ = third.read(&mut buf);
            third
                .write_all(
                    b"HTTP/1.1 409 Conflict\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
        });

        let agent = client(8);
        send(&agent, addr, "receiver", 1, 1, b"abcd").unwrap();
        let err = send(&agent, addr, "receiver", 1, 2, b"abcd").unwrap_err();
        assert!(err.contains("409"), "{err}");
        server.join().unwrap();
    }
}
