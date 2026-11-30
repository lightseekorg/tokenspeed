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

//! The PD control channel's ZMTP 3.0 NULL handshake and PUSH/PULL framing.
//!
//! Length checks precede payload reads; buffers grow only with received bytes.
//! Cancelled or failed I/O must retire its connection: a partial TCP
//! frame cannot be retried on the same stream. `net` owns that lifetime.

use std::{io, sync::mpsc, time::Duration};

use bytes::{Bytes, BytesMut};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufStream},
    net::{TcpListener, TcpStream},
    task::JoinSet,
};

const MAX_HANDSHAKE_FRAME_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) struct ReceiveLimits {
    pub max_frame_bytes: usize,
    pub max_message_bytes: usize,
    pub max_frames: usize,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

impl ReceiveLimits {
    fn frame_len(&self, length: u64) -> io::Result<usize> {
        let maximum = self.max_frame_bytes.min(isize::MAX as usize);
        if length > maximum as u64 {
            return Err(invalid(format!(
                "ZMTP frame bytes {length} exceeds receive limit {maximum}"
            )));
        }
        Ok(length as usize)
    }

    fn message_part(&self, bytes: usize, frames: usize, length: usize) -> io::Result<()> {
        if length > self.max_message_bytes.saturating_sub(bytes) {
            return Err(invalid(format!(
                "ZMTP multipart bytes {} exceeds receive limit {}",
                (bytes as u64).saturating_add(length as u64),
                self.max_message_bytes
            )));
        }
        if frames >= self.max_frames {
            return Err(invalid(format!(
                "ZMTP multipart frames {} exceeds receive limit {}",
                frames.saturating_add(1),
                self.max_frames
            )));
        }
        Ok(())
    }
}

struct Frame {
    command: bool,
    more: bool,
    body: Bytes,
}

struct Receiver {
    limits: ReceiveLimits,
    message_bytes: usize,
    message_frames: usize,
}

impl Receiver {
    fn new(limits: ReceiveLimits) -> Self {
        Self {
            limits,
            message_bytes: 0,
            message_frames: 0,
        }
    }

    async fn read_frame<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<Option<Frame>> {
        let mut flags = [0u8; 1];
        if reader.read(&mut flags).await? == 0 {
            return if self.message_frames == 0 {
                Ok(None)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated ZMTP multipart message",
                ))
            };
        }
        let flags = flags[0];
        if flags & !0x07 != 0 || flags & 0x05 == 0x05 {
            return Err(invalid(format!("invalid ZMTP frame flags {flags:#04x}")));
        }
        let command = flags & 0x04 != 0;
        let more = flags & 0x01 != 0;
        let length = if flags & 0x02 != 0 {
            reader.read_u64().await?
        } else {
            u64::from(reader.read_u8().await?)
        };
        let length = self.limits.frame_len(length)?;
        if !command {
            self.limits
                .message_part(self.message_bytes, self.message_frames, length)?;
        }
        let mut body = BytesMut::new();
        read_body(reader, length, &mut body).await?;
        if !command {
            self.message_bytes += length;
            self.message_frames += 1;
            if !more {
                self.message_bytes = 0;
                self.message_frames = 0;
            }
        }
        Ok(Some(Frame {
            command,
            more,
            body: body.freeze(),
        }))
    }
}

async fn read_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    length: usize,
    body: &mut BytesMut,
) -> io::Result<()> {
    // A length header alone must not allocate its advertised body.
    let mut chunk = [0u8; 8192];
    while body.len() < length {
        let remaining = (length - body.len()).min(chunk.len());
        let count = reader.read(&mut chunk[..remaining]).await?;
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated ZMTP frame body",
            ));
        }
        body.extend_from_slice(&chunk[..count]);
    }
    Ok(())
}

async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    flags: u8,
    body: &[u8],
) -> io::Result<()> {
    let mut header = [0u8; 9];
    header[0] = flags;
    let header_len = if body.len() > 255 {
        header[0] |= 0x02;
        header[1..].copy_from_slice(&(body.len() as u64).to_be_bytes());
        9
    } else {
        header[1] = body.len() as u8;
        2
    };
    writer.write_all(&header[..header_len]).await?;
    writer.write_all(body).await
}

#[derive(Clone, Copy)]
enum SocketType {
    Push,
    Pull,
}

impl SocketType {
    fn name(self) -> &'static [u8] {
        match self {
            Self::Push => b"PUSH",
            Self::Pull => b"PULL",
        }
    }

    fn peer(self) -> Self {
        match self {
            Self::Push => Self::Pull,
            Self::Pull => Self::Push,
        }
    }
}

fn greeting() -> [u8; 64] {
    let mut greeting = [0u8; 64];
    greeting[0] = 0xff;
    greeting[9] = 0x7f;
    greeting[10] = 3;
    greeting[12..16].copy_from_slice(b"NULL");
    greeting
}

fn take<'a>(body: &mut &'a [u8], length: usize) -> io::Result<&'a [u8]> {
    let value = body
        .get(..length)
        .ok_or_else(|| invalid("truncated ZMTP READY property"))?;
    *body = &body[length..];
    Ok(value)
}

fn check_ready(mut body: &[u8], expected: SocketType) -> io::Result<()> {
    let name_len = usize::from(take(&mut body, 1)?[0]);
    if take(&mut body, name_len)? != b"READY" {
        return Err(invalid("expected ZMTP READY command"));
    }
    let mut socket_type = None;
    while !body.is_empty() {
        let name_len = usize::from(take(&mut body, 1)?[0]);
        let name = take(&mut body, name_len)?;
        if name.is_empty() || !name.is_ascii() {
            return Err(invalid("invalid ZMTP READY property name"));
        }
        let length = u32::from_be_bytes(take(&mut body, 4)?.try_into().unwrap()) as usize;
        let value = take(&mut body, length)?;
        if name == b"Socket-Type" && socket_type.replace(value).is_some() {
            return Err(invalid("duplicate ZMTP Socket-Type property"));
        }
        // ZMTP permits additional metadata properties, including Identity.
    }
    if socket_type != Some(expected.name()) {
        return Err(invalid("incompatible ZMTP peer socket type"));
    }
    Ok(())
}

pub(super) struct Connection {
    io: BufStream<TcpStream>,
    receiver: Receiver,
}

impl Connection {
    pub(super) async fn connect(endpoint: &str, limits: ReceiveLimits) -> io::Result<Self> {
        let address = endpoint
            .strip_prefix("tcp://")
            .ok_or_else(|| invalid("PD requires a TCP endpoint"))?;
        let stream = TcpStream::connect(address).await?;
        Self::handshake(stream, SocketType::Push, limits).await
    }

    async fn handshake(
        stream: TcpStream,
        socket_type: SocketType,
        limits: ReceiveLimits,
    ) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        let mut connection = Self {
            io: BufStream::new(stream),
            receiver: Receiver::new(limits),
        };
        connection.io.write_all(&greeting()).await?;
        connection.io.flush().await?;
        let mut peer = [0u8; 64];
        connection.io.read_exact(&mut peer).await?;
        if peer[0] != 0xff || peer[9] != 0x7f || peer[10] < 3 || peer[12..32] != greeting()[12..32]
        {
            return Err(invalid("PD requires a ZMTP 3.x NULL greeting"));
        }
        let mut ready = b"\x05READY\x0bSocket-Type\x00\x00\x00\x04".to_vec();
        ready.extend_from_slice(socket_type.name());
        write_frame(&mut connection.io, 0x04, &ready).await?;
        connection.io.flush().await?;
        // Bound pre-READY metadata before reading its body, independently of
        // the larger data-frame budget retained by the connection's receiver.
        let mut handshake = Receiver::new(ReceiveLimits {
            max_frame_bytes: limits.max_frame_bytes.min(MAX_HANDSHAKE_FRAME_BYTES),
            ..limits
        });
        let frame = handshake
            .read_frame(&mut connection.io)
            .await?
            .ok_or_else(|| invalid("peer closed before ZMTP READY"))?;
        if !frame.command {
            return Err(invalid("expected ZMTP READY command frame"));
        }
        check_ready(&frame.body, socket_type.peer())?;
        Ok(connection)
    }

    /// InvalidData rejects a local message before any write; the connection
    /// remains usable. I/O failures may leave a partial frame on the stream.
    pub(super) async fn send(&mut self, frames: &[Bytes]) -> io::Result<()> {
        if frames.is_empty() {
            return Err(invalid("empty PD multipart message"));
        }
        // Check the complete message before writing any of it.
        let mut bytes = 0;
        for (count, frame) in frames.iter().enumerate() {
            let length = self.receiver.limits.frame_len(frame.len() as u64)?;
            self.receiver.limits.message_part(bytes, count, length)?;
            bytes += length;
        }
        for (index, frame) in frames.iter().enumerate() {
            write_frame(&mut self.io, u8::from(index + 1 < frames.len()), frame).await?;
        }
        self.io.flush().await
    }

    async fn recv(&mut self) -> io::Result<Option<Vec<Bytes>>> {
        let mut frames = Vec::new();
        while let Some(frame) = self.receiver.read_frame(&mut self.io).await? {
            if frame.command {
                return Err(invalid("unexpected command after ZMTP READY"));
            }
            frames.push(frame.body);
            if !frame.more {
                return Ok(Some(frames));
            }
        }
        Ok(None)
    }
}

async fn wait_after_accept_error(error: io::Error) {
    match error.kind() {
        io::ErrorKind::ConnectionAborted | io::ErrorKind::Interrupted => {}
        _ => {
            // Accept errors do not invalidate the listener or its peers. Delay
            // resource errors such as EMFILE to avoid a busy loop while retaining
            // the established connections and allowing cancellation to run.
            tracing::warn!(%error, "PD control accept failed; retrying");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

pub(super) async fn serve(
    listener: TcpListener,
    incoming: mpsc::Sender<Vec<Bytes>>,
    limits: ReceiveLimits,
    handshake_timeout: Duration,
) -> Result<(), String> {
    // The listener owns its peer tasks; dropping this set closes every stream.
    let mut peers = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        wait_after_accept_error(error).await;
                        continue;
                    }
                };
                let incoming = incoming.clone();
                peers.spawn(async move {
                    let result = async {
                        let mut connection = tokio::time::timeout(handshake_timeout,
                            Connection::handshake(stream, SocketType::Pull, limits)).await
                            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "ZMTP handshake timed out"))??;
                        while let Some(frames) = connection.recv().await? {
                            if incoming.send(frames).is_err() { return Ok(false); }
                        }
                        Ok::<_, io::Error>(true)
                    }.await;
                    match result {
                        Ok(connected) => connected,
                        Err(error) => {
                            tracing::warn!(%peer, %error, "PD control peer disconnected with error");
                            true
                        }
                    }
                });
            }
            finished = peers.join_next(), if !peers.is_empty() => {
                match finished {
                    Some(Ok(false)) => return Err("PD control business receiver disconnected".to_owned()),
                    // A peer owns only its connection; its loss does not stop the listener.
                    Some(Err(error)) => tracing::error!(%error, "PD control receive task failed"),
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "zmtp_tests.rs"]
mod tests;
