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

//! CPU collectives among the ranks of an engine: what the control plane's
//! gloo groups do today, without the GIL.
//!
//! Every pair of ranks shares one TCP connection. A collective blocks until
//! it completes, and every member of a group must run the same collectives
//! on it in the same order: the rank-identical ordering the control plane
//! keeps anyway (`docs/design/event-loop.md`). A reader thread per
//! connection drains the socket into a queue, so a send never waits on the
//! peer reading; a collective sends this rank's part to the members that
//! need it, then takes each part it needs from its sender's queue.
//!
//! Each frame names its collective's kind, group and sequence number on that
//! group, so a member that took another path fails loudly instead of reading
//! another collective's bytes. A peer that exits fails every collective
//! waiting on it.

use std::{
    collections::HashMap,
    io::{self, Read, Write},
    net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

/// What a mesh connection says first: who is calling.
const HELLO_MAGIC: u32 = 0x5453_434d; // "TSCM"

/// A collective failure; the ranks can no longer agree.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A socket operation failed.
    #[error("collective I/O: {0}")]
    Io(#[from] io::Error),
    /// The peers did not all connect in time.
    #[error("the mesh did not connect within {0:?}")]
    Timeout(Duration),
    /// An active collective exceeded its total send/receive budget.
    #[error("collective did not complete within {0:?}")]
    OperationTimeout(Duration),
    /// A timed-out mesh must be rebuilt, not reused with late frames.
    #[error("collective mesh is unusable after an operation timeout")]
    Unusable,
    /// The operation budget is zero or cannot be represented.
    #[error("collective timeout must be positive and representable")]
    InvalidTimeout,
    /// A connection did not introduce itself as a rank of this mesh.
    #[error("bad mesh handshake: {0}")]
    Handshake(String),
    /// The ranks do not form a valid group.
    #[error("invalid group: {0}")]
    InvalidGroup(String),
    /// A peer's connection closed.
    #[error("rank {0} left the mesh")]
    PeerClosed(usize),
    /// A peer sent a frame of another collective.
    #[error("rank {rank} is out of step: expected {expected:?}, received {received:?}")]
    Desync {
        /// The peer.
        rank: usize,
        /// The collective this rank is in.
        expected: Tag,
        /// The collective the peer sent.
        received: Tag,
    },
    /// The members passed reductions of different lengths.
    #[error("rank {rank} reduced {found} values, this rank {expected}")]
    LengthMismatch {
        /// The peer.
        rank: usize,
        /// Values this rank passed.
        expected: usize,
        /// Values the peer passed.
        found: usize,
    },
}

/// Which collective a frame belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tag {
    /// The collective's kind.
    pub kind: u8,
    /// Its group.
    pub group: u32,
    /// Its position among the group's collectives.
    pub sequence: u64,
}

const BROADCAST: u8 = 1;
const ALL_GATHER: u8 = 2;
const STARTUP_READY: u8 = 3;
const STARTUP_VOTE: u8 = 4;
/// Leave the launcher time to clean up before its 30 s shutdown limit.
const STARTUP_STOP_GRACE: Duration = Duration::from_secs(5);

/// An element-wise reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduce {
    /// The largest value.
    Max,
    /// The smallest value.
    Min,
    /// The sum.
    Sum,
}

/// A set of ranks that run collectives together, as one rank sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    id: u32,
    ranks: Vec<usize>,
    index: usize,
}

impl Group {
    /// The group `id` of `ranks` (global ranks, in member order), from
    /// `rank`'s side. Every member must use the same id for it, and no two
    /// groups the same id.
    pub fn new(id: u32, ranks: Vec<usize>, rank: usize) -> Result<Self, Error> {
        let mut sorted = ranks.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != ranks.len() {
            return Err(Error::InvalidGroup(format!("{ranks:?} repeats a rank")));
        }
        let index = ranks
            .iter()
            .position(|member| *member == rank)
            .ok_or_else(|| Error::InvalidGroup(format!("rank {rank} is not in {ranks:?}")))?;
        Ok(Self { id, ranks, index })
    }

    /// The group's members, as global ranks.
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// Members.
    pub fn size(&self) -> usize {
        self.ranks.len()
    }

    /// This rank's position among the members.
    pub fn index(&self) -> usize {
        self.index
    }
}

/// This rank's listening socket, bound before the ranks exchange addresses.
pub struct Listener(TcpListener);

impl Listener {
    /// Bind an ephemeral port on `host`.
    pub fn bind(host: &str) -> io::Result<Self> {
        TcpListener::bind((host, 0)).map(Self)
    }

    /// The bound port, for the address the other ranks dial.
    pub fn port(&self) -> io::Result<u16> {
        Ok(self.0.local_addr()?.port())
    }
}

type Frame = (Tag, Vec<u8>);

struct Peer {
    stream: TcpStream,
    frames: mpsc::Receiver<io::Result<Frame>>,
    reader: Option<thread::JoinHandle<()>>,
}

/// One rank's connections to every other rank.
pub struct Mesh {
    rank: usize,
    peers: Vec<Option<Peer>>,
    sequences: HashMap<u32, u64>,
    operation_timeout: Option<Duration>,
    unusable: bool,
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(stream: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    stream.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(stream: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    stream.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_frame(stream: &mut impl Read) -> io::Result<Frame> {
    let mut kind = [0; 1];
    stream.read_exact(&mut kind)?;
    let group = read_u32(stream)?;
    let sequence = read_u64(stream)?;
    let len = usize::try_from(read_u64(stream)?)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame too long"))?;
    let mut payload = vec![0; len];
    stream.read_exact(&mut payload)?;
    let tag = Tag {
        kind: kind[0],
        group,
        sequence,
    };
    Ok((tag, payload))
}

fn frame_header(tag: Tag, len: usize) -> Vec<u8> {
    let mut header = Vec::with_capacity(21);
    header.push(tag.kind);
    write_u32(&mut header, tag.group);
    header.extend_from_slice(&tag.sequence.to_le_bytes());
    header.extend_from_slice(&(len as u64).to_le_bytes());
    header
}

fn hello(rank: usize, world: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    write_u32(&mut out, HELLO_MAGIC);
    write_u32(&mut out, rank as u32);
    write_u32(&mut out, world as u32);
    out
}

fn remaining(deadline: Instant, timeout: Duration) -> Result<Duration, Error> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
        .ok_or(Error::Timeout(timeout))
}

type Deadline = Option<(Instant, Duration)>;

fn operation_deadline(timeout: Option<Duration>) -> Result<Deadline, Error> {
    timeout
        .map(|budget| {
            if budget.is_zero() {
                return Err(Error::InvalidTimeout);
            }
            Instant::now()
                .checked_add(budget)
                .map(|end| (end, budget))
                .ok_or(Error::InvalidTimeout)
        })
        .transpose()
}

fn operation_remaining(deadline: (Instant, Duration)) -> Result<Duration, Error> {
    deadline
        .0
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
        .ok_or(Error::OperationTimeout(deadline.1))
}

/// Wakes a worker waiting in a blocking collective during shutdown.
pub struct Interrupt(Vec<TcpStream>);
impl Interrupt {
    /// Shut down the private mesh, including any pending read.
    pub fn shutdown(&self) {
        for stream in &self.0 {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

impl Mesh {
    /// Set a per-collective budget for active operations. None preserves unbounded
    /// waits. Use the explicit per-call override for intentional idle ingress waits.
    pub fn set_operation_timeout(&mut self, timeout: Option<Duration>) -> Result<(), Error> {
        operation_deadline(timeout)?;
        self.operation_timeout = timeout;
        Ok(())
    }

    fn finish_operation<T>(&mut self, result: Result<T, Error>) -> Result<T, Error> {
        if matches!(result, Err(Error::OperationTimeout(_))) {
            self.unusable = true;
            for peer in self.peers.iter().flatten() {
                let _ = peer.stream.shutdown(Shutdown::Both);
            }
        }
        result
    }

    /// Obtain a shutdown handle without sharing the mesh's sequence space.
    pub fn interrupt_handle(&self) -> io::Result<Interrupt> {
        self.peers
            .iter()
            .flatten()
            .map(|p| p.stream.try_clone())
            .collect::<io::Result<Vec<_>>>()
            .map(Interrupt)
    }

    /// Connect `rank` to every other rank of `addresses` (`host:port`, one
    /// per rank, in rank order). Every rank calls this; it returns once
    /// every connection is up, so it is also a barrier.
    pub fn connect(
        rank: usize,
        listener: Listener,
        addresses: &[String],
        timeout: Duration,
    ) -> Result<Self, Error> {
        let world = addresses.len();
        if rank >= world {
            return Err(Error::InvalidGroup(format!(
                "rank {rank} of a {world}-rank mesh"
            )));
        }
        let deadline = Instant::now() + timeout;
        let mut streams: Vec<Option<TcpStream>> = (0..world).map(|_| None).collect();

        // Each rank dials the lower ranks and accepts the higher ones.
        for (peer, address) in addresses.iter().enumerate().take(rank) {
            let stream = Self::dial(address, deadline, timeout)?;
            (&stream).write_all(&hello(rank, world))?;
            streams[peer] = Some(stream);
        }
        let listener = listener.0;
        listener.set_nonblocking(true)?;
        let mut expected = world - rank - 1;
        while expected > 0 {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(remaining(deadline, timeout)?))?;
                    let mut reader = &stream;
                    let (magic, peer, peer_world) = (
                        read_u32(&mut reader)?,
                        read_u32(&mut reader)? as usize,
                        read_u32(&mut reader)? as usize,
                    );
                    if magic != HELLO_MAGIC || peer_world != world || peer <= rank || peer >= world
                    {
                        return Err(Error::Handshake(format!(
                            "magic {magic:#x} rank {peer} of {peer_world} at rank {rank} of {world}"
                        )));
                    }
                    if streams[peer].is_some() {
                        return Err(Error::Handshake(format!("rank {peer} connected twice")));
                    }
                    stream.set_read_timeout(None)?;
                    streams[peer] = Some(stream);
                    expected -= 1;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    remaining(deadline, timeout)?;
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => return Err(error.into()),
            }
        }

        let mut peers = Vec::with_capacity(world);
        for (peer, stream) in streams.into_iter().enumerate() {
            let Some(stream) = stream else {
                peers.push(None);
                continue;
            };
            stream.set_nodelay(true)?;
            let mut reading = stream.try_clone()?;
            let (sender, frames) = mpsc::channel();
            let reader = thread::Builder::new()
                .name(format!("ts-mesh-{peer}"))
                .spawn(move || loop {
                    let frame = read_frame(&mut reading);
                    let failed = frame.is_err();
                    if sender.send(frame).is_err() || failed {
                        return;
                    }
                })?;
            peers.push(Some(Peer {
                stream,
                frames,
                reader: Some(reader),
            }));
        }
        tracing::info!(rank, world, "collective mesh connected");
        Ok(Self {
            rank,
            peers,
            sequences: HashMap::new(),
            operation_timeout: None,
            unusable: false,
        })
    }

    fn dial(address: &str, deadline: Instant, timeout: Duration) -> Result<TcpStream, Error> {
        let resolved: Vec<_> = address.to_socket_addrs()?.collect();
        let target = *resolved
            .first()
            .ok_or_else(|| Error::Handshake(format!("{address} resolves to nothing")))?;
        loop {
            match TcpStream::connect_timeout(&target, remaining(deadline, timeout)?) {
                Ok(stream) => return Ok(stream),
                // The peer bound its listener before publishing the address,
                // so a refusal is transient only while it starts up.
                Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// This rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of ranks in the rendezvous, including this rank.
    pub fn world_size(&self) -> usize {
        self.peers.len()
    }

    fn next_tag(&mut self, kind: u8, group: &Group) -> Tag {
        let sequence = self.sequences.entry(group.id).or_insert(0);
        *sequence += 1;
        Tag {
            kind,
            group: group.id,
            sequence: *sequence,
        }
    }

    fn peer(&mut self, rank: usize) -> &mut Peer {
        self.peers[rank]
            .as_mut()
            .expect("a member other than this rank")
    }

    fn send(
        &mut self,
        rank: usize,
        tag: Tag,
        payload: &[u8],
        deadline: Deadline,
    ) -> Result<(), Error> {
        let header = frame_header(tag, payload.len());
        let stream = &mut self.peer(rank).stream;
        for mut part in [header.as_slice(), payload] {
            while !part.is_empty() {
                stream.set_write_timeout(deadline.map(operation_remaining).transpose()?)?;
                match stream.write(part) {
                    Ok(0) => return Err(Error::PeerClosed(rank)),
                    Ok(written) => part = &part[written..],
                    Err(error) => match error.kind() {
                        io::ErrorKind::Interrupted => continue,
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                            if deadline.is_some() =>
                        {
                            return Err(Error::OperationTimeout(deadline.unwrap().1));
                        }
                        io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset => {
                            return Err(Error::PeerClosed(rank))
                        }
                        _ => return Err(Error::Io(error)),
                    },
                }
            }
        }
        Ok(())
    }

    fn receive(
        &mut self,
        rank: usize,
        expected: Tag,
        deadline: Deadline,
    ) -> Result<Vec<u8>, Error> {
        let frames = &self.peer(rank).frames;
        let frame = match deadline {
            Some(deadline) => frames
                .recv_timeout(operation_remaining(deadline)?)
                .map_err(|error| match error {
                    mpsc::RecvTimeoutError::Timeout => Error::OperationTimeout(deadline.1),
                    mpsc::RecvTimeoutError::Disconnected => Error::PeerClosed(rank),
                })?,
            None => frames.recv().map_err(|_| Error::PeerClosed(rank))?,
        };
        Self::decode_frame(rank, expected, frame)
    }

    fn decode_frame(
        rank: usize,
        expected: Tag,
        frame: io::Result<Frame>,
    ) -> Result<Vec<u8>, Error> {
        let (received, payload) = frame.map_err(|error| match error.kind() {
            io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset => {
                Error::PeerClosed(rank)
            }
            _ => Error::Io(error),
        })?;
        if received != expected {
            return Err(Error::Desync {
                rank,
                expected,
                received,
            });
        }
        Ok(payload)
    }

    /// Wait for registration, then vote on entering the first serving round.
    /// Cancellation is terminal. Only an explicit negative vote permits a
    /// clean stop; losing a peer without a vote is a collective error.
    pub fn startup_barrier(&mut self, group: &Group, stop: &AtomicBool) -> Result<bool, Error> {
        if self.unusable {
            return Err(Error::Unusable);
        }
        let result = self.startup_inner(group, stop);
        self.finish_operation(result)
    }

    fn startup_inner(&mut self, group: &Group, stop: &AtomicBool) -> Result<bool, Error> {
        if group.size() == 1 {
            self.unusable = stop.load(Ordering::Relaxed);
            return Ok(!self.unusable);
        }
        let ready = self.next_tag(STARTUP_READY, group);
        let vote = self.next_tag(STARTUP_VOTE, group);
        let mut pending: Vec<_> = group
            .ranks()
            .iter()
            .copied()
            .filter(|&rank| rank != self.rank)
            .map(|rank| (rank, ready))
            .collect();
        let mut closed = self.announce_startup(
            group,
            ready,
            &[],
            operation_deadline(self.operation_timeout)?,
        )?;
        let mut voted = false;
        let mut deadline = None;
        let mut cancelled = false;
        loop {
            // Once we vote yes, shutdown belongs to the normal serving relay.
            // Never abandon the first round after a peer can have seen yes.
            if !voted {
                cancelled |= stop.load(Ordering::Relaxed);
                if cancelled || pending.iter().all(|&(_, tag)| tag == vote) {
                    let payload = [u8::from(!cancelled)];
                    deadline = operation_deadline(self.operation_timeout)?;
                    closed = self
                        .announce_startup(group, vote, &payload, deadline)?
                        .or(closed);
                    voted = true;
                }
            }
            if cancelled {
                self.unusable = true;
                return Ok(false);
            }
            // A stop after a yes vote must wait for the group, but only
            // within the remaining budget or a shorter shutdown grace.
            if voted && stop.load(Ordering::Relaxed) {
                let grace = Instant::now() + STARTUP_STOP_GRACE;
                if deadline.is_none_or(|(end, _)| end > grace) {
                    deadline = Some((grace, STARTUP_STOP_GRACE));
                }
            }
            // Check even with queued frames and before returning success.
            // A descheduled worker can wake up with a late yes already queued.
            if let Some(limit) = deadline {
                operation_remaining(limit)?;
            }
            if pending.is_empty() {
                return closed.map_or(Ok(true), |rank| Err(Error::PeerClosed(rank)));
            }
            // Check every queue so a missing owner cannot hide another
            // member's cancellation. No registration deadline runs here.
            let mut progressed = false;
            for i in (0..pending.len()).rev() {
                let (rank, tag) = pending[i];
                let frame = match self.peer(rank).frames.try_recv() {
                    Ok(frame) => frame,
                    Err(mpsc::TryRecvError::Empty) => continue,
                    Err(mpsc::TryRecvError::Disconnected) => return Err(Error::PeerClosed(rank)),
                };
                let payload = Self::decode_frame(rank, tag, frame)?;
                progressed = true;
                if tag == ready {
                    pending[i].1 = vote;
                } else {
                    match payload.as_slice() {
                        [0] => cancelled = true,
                        [1] => {}
                        _ => {
                            return Err(Error::Handshake(format!(
                                "invalid startup vote from rank {rank}"
                            )))
                        }
                    }
                    pending.swap_remove(i);
                }
            }
            if !progressed {
                let pause = Duration::from_millis(2);
                let remaining = deadline.map(operation_remaining).transpose()?;
                thread::sleep(remaining.unwrap_or(pause).min(pause));
            }
        }
    }

    fn announce_startup(
        &mut self,
        group: &Group,
        tag: Tag,
        payload: &[u8],
        deadline: Deadline,
    ) -> Result<Option<usize>, Error> {
        // A stalled write cannot observe a signal while inside the kernel.
        let deadline = deadline.or(operation_deadline(Some(STARTUP_STOP_GRACE))?);
        let mut closed = None;
        for &rank in group.ranks() {
            if rank != self.rank {
                // A cancelling member can send both frames and leave before
                // our write. Drain its queued vote before reporting closure.
                match self.send(rank, tag, payload, deadline) {
                    Err(Error::PeerClosed(_)) => closed = Some(rank),
                    result => result?,
                }
            }
        }
        Ok(closed)
    }

    /// The payload of the member at `root` (an index into the group), on
    /// every member. Members other than the root pass any payload; it is
    /// ignored.
    pub fn broadcast(
        &mut self,
        group: &Group,
        root: usize,
        payload: Vec<u8>,
    ) -> Result<Vec<u8>, Error> {
        self.broadcast_with_timeout(group, root, payload, self.operation_timeout)
    }

    /// Override the budget for this call. None allows an idle follower to wait
    /// for frontend work; it must still be interrupted during launcher shutdown.
    pub fn broadcast_with_timeout(
        &mut self,
        group: &Group,
        root: usize,
        payload: Vec<u8>,
        timeout: Option<Duration>,
    ) -> Result<Vec<u8>, Error> {
        if self.unusable {
            return Err(Error::Unusable);
        }
        let deadline = operation_deadline(timeout)?;
        let result = self.broadcast_inner(group, root, payload, deadline);
        self.finish_operation(result)
    }

    fn broadcast_inner(
        &mut self,
        group: &Group,
        root: usize,
        payload: Vec<u8>,
        deadline: Deadline,
    ) -> Result<Vec<u8>, Error> {
        if group.size() == 1 {
            return Ok(payload);
        }
        let tag = self.next_tag(BROADCAST, group);
        if group.index() == root {
            for (index, &member) in group.ranks().iter().enumerate() {
                if index != root {
                    self.send(member, tag, &payload, deadline)?;
                }
            }
            Ok(payload)
        } else {
            self.receive(group.ranks()[root], tag, deadline)
        }
    }

    /// Every member's payload, in member order.
    pub fn all_gather(&mut self, group: &Group, payload: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        self.all_gather_with_timeout(group, payload, self.operation_timeout)
    }

    /// Override the budget for this call, including intentional idle relay rounds.
    pub fn all_gather_with_timeout(
        &mut self,
        group: &Group,
        payload: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if self.unusable {
            return Err(Error::Unusable);
        }
        let deadline = operation_deadline(timeout)?;
        let result = self.all_gather_inner(group, payload, deadline);
        self.finish_operation(result)
    }

    fn all_gather_inner(
        &mut self,
        group: &Group,
        payload: &[u8],
        deadline: Deadline,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if group.size() == 1 {
            return Ok(vec![payload.to_vec()]);
        }
        let tag = self.next_tag(ALL_GATHER, group);
        for (index, &member) in group.ranks().iter().enumerate() {
            if index != group.index() {
                self.send(member, tag, payload, deadline)?;
            }
        }
        let mut gathered = Vec::with_capacity(group.size());
        for (index, &member) in group.ranks().iter().enumerate() {
            if index == group.index() {
                gathered.push(payload.to_vec());
            } else {
                gathered.push(self.receive(member, tag, deadline)?);
            }
        }
        Ok(gathered)
    }

    /// `values` reduced element-wise across the members.
    pub fn all_reduce(
        &mut self,
        group: &Group,
        values: &[i64],
        op: Reduce,
    ) -> Result<Vec<i64>, Error> {
        let mut rows = self.all_gather_i64(group, values)?.into_iter();
        let mut reduced = rows.next().expect("a group has a member");
        for row in rows {
            for (out, value) in reduced.iter_mut().zip(row) {
                *out = match op {
                    Reduce::Max => (*out).max(value),
                    Reduce::Min => (*out).min(value),
                    Reduce::Sum => *out + value,
                };
            }
        }
        Ok(reduced)
    }

    /// Every member's `values`, in member order; all of the same length.
    pub fn all_gather_i64(
        &mut self,
        group: &Group,
        values: &[i64],
    ) -> Result<Vec<Vec<i64>>, Error> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let gathered = self.all_gather(group, &bytes)?;
        let mut rows = Vec::with_capacity(gathered.len());
        for (index, row) in gathered.into_iter().enumerate() {
            if row.len() != bytes.len() {
                return Err(Error::LengthMismatch {
                    rank: group.ranks()[index],
                    expected: values.len(),
                    found: row.len() / 8,
                });
            }
            rows.push(
                row.chunks_exact(8)
                    .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("eight bytes")))
                    .collect(),
            );
        }
        Ok(rows)
    }
}

impl Drop for Mesh {
    fn drop(&mut self) {
        for peer in self.peers.iter_mut().flatten() {
            let _ = peer.stream.shutdown(Shutdown::Both);
            if let Some(reader) = peer.reader.take() {
                let _ = reader.join();
            }
        }
    }
}

#[cfg(test)]
mod startup_tests {
    use super::*;

    fn pair() -> (Mesh, Mesh) {
        let a = Listener::bind("127.0.0.1").unwrap();
        let b = Listener::bind("127.0.0.1").unwrap();
        let addresses = [&a, &b].map(|l| format!("127.0.0.1:{}", l.port().unwrap()));
        let endpoints = addresses.clone();
        let timeout = Duration::from_secs(5);
        let worker = thread::spawn(move || Mesh::connect(0, a, &endpoints, timeout).unwrap());
        let peer = Mesh::connect(1, b, &addresses, timeout).unwrap();
        (worker.join().unwrap(), peer)
    }

    fn receive_yes(peer: &mut Mesh) -> (Group, Tag, Deadline) {
        let group = Group::new(1, vec![0, 1], 1).unwrap();
        let ready = peer.next_tag(STARTUP_READY, &group);
        let vote = peer.next_tag(STARTUP_VOTE, &group);
        let deadline = operation_deadline(Some(Duration::from_secs(5))).unwrap();
        peer.send(0, ready, &[], deadline).unwrap();
        peer.receive(0, ready, deadline).unwrap();
        assert_eq!(peer.receive(0, vote, deadline).unwrap(), [1]);
        (group, vote, deadline)
    }

    #[test]
    fn shutdown_between_readiness_and_first_round() {
        for cancel_peer in [true, false] {
            let (mut mesh, mut peer) = pair();
            let timeout = Duration::from_secs(5);
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let flag = stop.clone();
            let worker = thread::spawn(move || {
                mesh.set_operation_timeout(Some(timeout)).unwrap();
                let group = Group::new(1, vec![0, 1], 0).unwrap();
                let entered = mesh.startup_barrier(&group, &flag).unwrap();
                if entered {
                    assert!(flag.load(Ordering::Relaxed));
                    mesh.all_gather(&group, &[1]).unwrap();
                }
                entered
            });
            peer.set_operation_timeout(Some(timeout)).unwrap();
            let (group, vote, deadline) = receive_yes(&mut peer);
            stop.store(true, Ordering::Relaxed);
            peer.send(0, vote, &[u8::from(!cancel_peer)], deadline)
                .unwrap();
            if !cancel_peer {
                peer.all_gather(&group, &[1]).unwrap();
            }
            drop(peer);
            assert_eq!(worker.join().unwrap(), !cancel_peer);
        }
    }

    #[test]
    fn stopped_voter_cannot_wait_forever_or_reuse_a_timed_out_mesh() {
        for timeout in [Some(Duration::from_millis(200)), None] {
            let (mut mesh, mut peer) = pair();
            let limit = Duration::from_secs(15);
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let flag = stop.clone();
            let (tx, rx) = mpsc::channel();
            let worker = thread::spawn(move || {
                mesh.set_operation_timeout(timeout).unwrap();
                let group = Group::new(1, vec![0, 1], 0).unwrap();
                let result = mesh.startup_barrier(&group, &flag);
                tx.send(result).unwrap();
                assert!(matches!(mesh.all_gather(&group, &[]), Err(Error::Unusable)));
            });
            receive_yes(&mut peer);
            stop.store(true, Ordering::Relaxed);
            // Keep the peer connected without voting. A timeout is a real
            // failure: local shutdown cannot retract the yes seen by a peer.
            let result = rx.recv_timeout(limit).unwrap();
            assert!(
                matches!(result, Err(Error::OperationTimeout(t)) if t == timeout.unwrap_or(Duration::from_secs(5)))
            );
            worker.join().unwrap();
        }
    }
}
