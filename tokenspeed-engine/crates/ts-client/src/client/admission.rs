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

//! Admission for a frontend connected to one encoder. The worker advertises
//! its TP-wide limits and reports the exact inputs whose leases have ended.

use std::{
    collections::HashSet,
    fs::File,
    hash::{BuildHasher, RandomState},
    io,
    ops::Range,
};

use tempfile::TempPath;
use tokio::sync::{watch, Mutex as AsyncMutex};
use ts_wire::{
    frames::{EncodeInputsReleased, REQ_TYPE_ENCODE_TRACKED, REQ_TYPE_ENCODE_WITHDRAW},
    handshake::EncoderCapacity,
};

use super::{
    lock, Arc, Bytes, Duration, EncodeRequest, EngineClient, Error, HashMap, Instant, JoinHandle,
    Mutex, Result, Shared, StreamError,
};

/// An input refused locally, before the first send of a prompt.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// Retrying the same prompt cannot help.
    #[error("prompt exceeds the encoder input limits")]
    InputTooLarge,
    /// Other prompts temporarily occupy the required capacity.
    #[error("encoder input window is full")]
    Overloaded,
    /// Invalid input, unsupported encoder or lost connection.
    #[error(transparent)]
    Client(#[from] Error),
}

enum Progress {
    Reserved,
    Sent(Instant),
    WithdrawalQueued,
    WithdrawalSent(Instant),
}

struct Entry {
    bytes: u64,
    progress: Progress,
}

struct State {
    next: u64,
    bytes: u64,
    entries: HashMap<u64, Entry>,
}

impl State {
    fn remove(&mut self, ticket: u64) {
        if let Some(entry) = self.entries.remove(&ticket) {
            self.bytes -= entry.bytes;
        }
    }
}

pub(super) struct Inputs {
    limit: EncoderCapacity,
    state: Mutex<State>,
    writer: AsyncMutex<()>,
}

impl Inputs {
    pub(super) fn new(limit: EncoderCapacity) -> Self {
        Self {
            limit,
            state: Mutex::new(State {
                // A late receipt from an earlier connection must not refund
                // the first reservation on a new one.
                next: RandomState::new().hash_one(()) >> 1,
                bytes: 0,
                entries: HashMap::new(),
            }),
            writer: AsyncMutex::new(()),
        }
    }

    pub(super) fn release(&self, ack: EncodeInputsReleased, engine_index: u16) {
        if ack.engine_index != engine_index {
            return;
        }
        let mut state = lock(&self.state);
        for ticket in ack.tickets {
            if state
                .entries
                .get(&ticket)
                .is_some_and(|e| !matches!(e.progress, Progress::Reserved))
            {
                state.remove(ticket);
            }
        }
    }
}

impl EngineClient {
    /// Reserve all items of a prompt before copying their CPU tensors.
    /// Each size includes the item's pixel bytes. Submission charges the
    /// exact frame and shared tensor sizes before starting the first send.
    pub fn try_reserve_inputs(
        &self,
        sizes: &[u64],
    ) -> std::result::Result<InputReservation, InputError> {
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason).into());
        }
        let inputs =
            self.shared.inputs.as_ref().ok_or_else(|| {
                Error::InvalidRequest("use accept_encoder to reserve inputs".into())
            })?;
        if sizes.is_empty() || sizes.contains(&0) {
            return Err(Error::InvalidRequest("expected nonempty encoder inputs".into()).into());
        }
        let bytes = total_bytes(sizes)?;
        let count = sizes.len() as u64;
        if count > inputs.limit.items || bytes > inputs.limit.bytes {
            return Err(InputError::InputTooLarge);
        }
        let mut state = lock(&inputs.state);
        if count > inputs.limit.items - state.entries.len() as u64
            || bytes > inputs.limit.bytes - state.bytes
        {
            return Err(InputError::Overloaded);
        }
        let first = state.next;
        state.next = first.checked_add(count).ok_or(InputError::InputTooLarge)?;
        state.bytes += bytes;
        let tickets = first..state.next;
        for (ticket, &bytes) in tickets.clone().zip(sizes) {
            state.entries.insert(
                ticket,
                Entry {
                    bytes,
                    progress: Progress::Reserved,
                },
            );
        }
        Ok(InputReservation {
            shared: self.shared.clone(),
            tickets,
            segments: Vec::new(),
        })
    }

    /// Reserved or submitted items and bytes. None on a conventional connection.
    pub fn pending_inputs(&self) -> Option<(usize, u64)> {
        let state = lock(&self.shared.inputs.as_ref()?.state);
        Some((state.entries.len(), state.bytes))
    }
}

fn total_bytes(sizes: &[u64]) -> std::result::Result<u64, InputError> {
    sizes
        .iter()
        .try_fold(0u64, |sum, &size| sum.checked_add(size))
        .ok_or(InputError::InputTooLarge)
}

struct PixelSegment {
    path: TempPath,
    bytes: u64,
}

impl PixelSegment {
    fn matches(&self, handle: &ts_wire::ShmTensorHandle) -> bool {
        self.path.file_name() == Some(handle.shm_name.as_ref())
            && handle.nbytes() == Some(self.bytes)
            && self
                .path
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == self.bytes)
    }
}

/// A whole prompt. Unsent items return their capacity when dropped.
pub struct InputReservation {
    shared: Arc<Shared>,
    tickets: Range<u64>,
    // In request order. The reservation owns each name until dispatch.
    segments: Vec<PixelSegment>,
}

impl Drop for InputReservation {
    fn drop(&mut self) {
        self.segments.clear();
        let mut state = lock(&self.shared.inputs.as_ref().expect("encoder").state);
        for ticket in self.tickets.clone() {
            if state
                .entries
                .get(&ticket)
                .is_some_and(|e| matches!(e.progress, Progress::Reserved))
            {
                state.remove(ticket);
            }
        }
    }
}

impl InputReservation {
    /// Create a private Linux SHM file for the next reserved input, in order.
    /// Write the tensor bytes and close the file before submitting its name
    /// in `feature_shm`. Dropping the reservation removes all unsent files.
    pub fn create_shm(&mut self, bytes: u64) -> io::Result<(String, File)> {
        let ticket = self.tickets.start + self.segments.len() as u64;
        let inputs = self.shared.inputs.as_ref().expect("encoder");
        if !self.tickets.contains(&ticket)
            || bytes == 0
            || bytes > lock(&inputs.state).entries[&ticket].bytes
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pixel tensor exceeds its reservation",
            ));
        }
        let (file, path) = tempfile::Builder::new()
            .prefix("tsenc_")
            .rand_bytes(24)
            .tempfile_in("/dev/shm")?
            .into_parts();
        // The encoder must reopen the file even under a restrictive umask.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        let name = path
            .file_name()
            .expect("temporary file")
            .to_string_lossy()
            .into_owned();
        self.segments.push(PixelSegment { path, bytes });
        Ok((name, file))
    }

    /// Serialize and start sending one request per reserved item.
    pub fn submit(
        self,
        requests: &[EncodeRequest],
    ) -> std::result::Result<EncodeSubmission, InputError> {
        self.submit_frames(requests.iter().map(ts_wire::encode_frames).collect())
    }

    /// Validate and send a prompt. Frames exclude the request type and ticket.
    pub fn submit_frames(
        self,
        items: Vec<Vec<Bytes>>,
    ) -> std::result::Result<EncodeSubmission, InputError> {
        Ok(self.prepare_frames(items)?.submit())
    }

    /// Check the entire prompt and charge frames plus shared pixels without
    /// starting a write. Preparation can run on a worker thread, including
    /// reclaiming all temporary files if the prompt is refused.
    pub fn prepare_frames(
        self,
        items: Vec<Vec<Bytes>>,
    ) -> std::result::Result<PreparedInputs, InputError> {
        if let Some(reason) = self.shared.closed() {
            return Err(Error::Unavailable(reason).into());
        }
        if items.len() as u64 != self.tickets.end - self.tickets.start {
            return Err(
                Error::InvalidRequest("expected one request per reservation".into()).into(),
            );
        }
        let mut rooms = HashSet::new();
        let mut sizes = Vec::with_capacity(items.len());
        for (index, frames) in items.iter().enumerate() {
            if frames.is_empty() {
                return Err(Error::InvalidRequest("empty encoder request".into()).into());
            }
            let req: EncodeRequest = ts_wire::decode_frames(frames).map_err(Error::from)?;
            let [item] = &req.items[..] else {
                return Err(
                    Error::InvalidRequest("expected one item per encoder input".into()).into(),
                );
            };
            if item.encoded.is_some()
                || item.encoded_deepstack.is_some()
                || !rooms.insert(req.bootstrap_room)
            {
                return Err(Error::InvalidRequest(
                    "expected unencoded inputs in distinct rooms".into(),
                )
                .into());
            }
            let pixels = match (&item.feature, &item.feature_shm, self.segments.get(index)) {
                (Some(_), None, None) => 0,
                (None, Some(handle), Some(segment)) if segment.matches(handle) => segment.bytes,
                _ => {
                    return Err(Error::InvalidRequest(
                        "expected inline pixels or this reservation's SHM segment".into(),
                    )
                    .into())
                }
            };
            let bytes = frames.iter().map(|frame| frame.len() as u64).sum::<u64>();
            sizes.push(bytes.checked_add(pixels).ok_or(InputError::InputTooLarge)?);
        }
        let bytes = total_bytes(&sizes)?;
        let inputs = self.shared.inputs.as_ref().expect("encoder");
        if bytes > inputs.limit.bytes {
            return Err(InputError::InputTooLarge);
        }
        {
            let mut state = lock(&inputs.state);
            let reserved: u64 = self.tickets.clone().map(|t| state.entries[&t].bytes).sum();
            let others = state.bytes - reserved;
            if bytes > inputs.limit.bytes - others {
                return Err(InputError::Overloaded);
            }
            state.bytes = others + bytes;
            for (ticket, bytes) in self.tickets.clone().zip(sizes) {
                state.entries.get_mut(&ticket).expect("reserved").bytes = bytes;
            }
        }

        Ok(PreparedInputs {
            reservation: self,
            items,
        })
    }
}

/// A checked prompt. Drop it to cancel before any descriptor is sent.
pub struct PreparedInputs {
    reservation: InputReservation,
    items: Vec<Vec<Bytes>>,
}

impl PreparedInputs {
    /// Start all writes without waiting for the socket.
    pub fn submit(mut self) -> EncodeSubmission {
        let shared = self.reservation.shared.clone();
        let tickets = self.reservation.tickets.clone();
        let (cancel, cancelled) = watch::channel(false);
        let sent = shared.runtime.spawn(async move {
            let result = self.write(cancelled).await;
            if result.is_err() && !self.reservation.segments.is_empty() {
                // Reclaim unsent tmpfs pages off the socket runtime. Wait for
                // the refund before wait_sent reports the failure.
                let _ = tokio::task::spawn_blocking(move || drop(self)).await;
            }
            result
        });
        EncodeSubmission {
            shared,
            tickets,
            cancel,
            sent: Some(sent),
        }
    }

    async fn write(&mut self, mut cancelled: watch::Receiver<bool>) -> Result<()> {
        let reservation = &mut self.reservation;
        let inputs = reservation.shared.inputs.as_ref().expect("encoder");
        for (index, (ticket, mut payload)) in reservation
            .tickets
            .clone()
            .zip(self.items.drain(..))
            .enumerate()
        {
            // Never interrupt a multipart write. A withdrawal takes the
            // same lock, so it cannot overtake the corresponding input.
            let _writer = tokio::select! {
                biased;
                Ok(_) = cancelled.wait_for(|&stop| stop) => return Err(withdrawn()),
                writer = inputs.writer.lock() => writer,
            };
            {
                // A cancellation can race the writer acquisition. Check
                // again under the lock that schedules withdrawals.
                let mut state = lock(&inputs.state);
                if *cancelled.borrow() {
                    return Err(withdrawn());
                }
                state.entries.get_mut(&ticket).expect("reserved").progress =
                    Progress::Sent(Instant::now());
            }
            let mut frames = envelope(REQ_TYPE_ENCODE_TRACKED, ticket);
            frames.append(&mut payload);
            if let Err(error) = reservation
                .shared
                .send_input(frames, reservation.segments.get_mut(index))
                .await
            {
                if unsent(&error) {
                    // Let the reservation refund this ticket after removing its file.
                    if let Some(entry) = lock(&inputs.state).entries.get_mut(&ticket) {
                        entry.progress = Progress::Reserved;
                    }
                }
                return Err(error);
            }
        }
        Ok(())
    }
}

/// A closed connection refuses before sending. The ROUTER's only Other
/// error is an unknown peer, before it queues the first frame.
fn unsent(error: &Error) -> bool {
    matches!(
        error,
        Error::Unavailable(_) | Error::Zmq(zeromq::ZmqError::Other(_))
    )
}

fn withdrawn() -> Error {
    Error::InvalidRequest("encoder input withdrawn".into())
}

fn envelope(kind: u8, ticket: u64) -> Vec<Bytes> {
    vec![
        Bytes::copy_from_slice(&[kind]),
        Bytes::copy_from_slice(&ticket.to_le_bytes()),
    ]
}

/// Sends start immediately. Dropping this handle leaves the prompt submitted.
pub struct EncodeSubmission {
    shared: Arc<Shared>,
    tickets: Range<u64>,
    cancel: watch::Sender<bool>,
    sent: Option<JoinHandle<Result<()>>>,
}

impl EncodeSubmission {
    /// Take the send waiter once. Prefill may register concurrently.
    pub fn wait_sent(&mut self) -> impl std::future::Future<Output = Result<()>> + Send + 'static {
        let sent = self.sent.take();
        async move {
            sent.ok_or_else(|| Error::InvalidRequest("already waiting for encoder inputs".into()))?
                .await
                .map_err(|e| Error::Unavailable(StreamError::Transport(e.to_string())))?
        }
    }

    /// Stop queued writes and withdraw the remaining items from the worker.
    /// Sent inputs still count until every encoder rank retires them.
    pub fn withdraw(self) {
        self.cancel.send_replace(true);
        self.shared.withdraw_inputs(self.tickets);
    }
}

impl Shared {
    fn withdraw_inputs(self: &Arc<Self>, tickets: impl IntoIterator<Item = u64>) {
        let inputs = self.inputs.as_ref().expect("encoder");
        let mut pending = Vec::new();
        {
            let mut state = lock(&inputs.state);
            for ticket in tickets {
                // A receipt or another withdrawal may have won the race.
                if let Some(entry) = state.entries.get_mut(&ticket) {
                    if matches!(entry.progress, Progress::Sent(_)) {
                        entry.progress = Progress::WithdrawalQueued;
                        pending.push(ticket);
                    }
                }
            }
        }
        // Checking release deadlines must not wait behind a stalled upload.
        if pending.is_empty() {
            return;
        }
        let client = self.clone();
        self.runtime.spawn(async move {
            for ticket in pending {
                let inputs = client.inputs.as_ref().expect("encoder");
                let _writer = inputs.writer.lock().await;
                if !lock(&inputs.state).entries.contains_key(&ticket) {
                    continue;
                }
                if client
                    .send_input(envelope(REQ_TYPE_ENCODE_WITHDRAW, ticket), None)
                    .await
                    .is_err()
                {
                    break;
                }
                // Only a sent withdrawal can be overdue. The original
                // receipt may already have arrived during the write.
                if let Some(entry) = lock(&inputs.state).entries.get_mut(&ticket) {
                    entry.progress = Progress::WithdrawalSent(Instant::now());
                }
            }
        });
    }

    async fn send_input(
        &self,
        frames: Vec<Bytes>,
        mut segment: Option<&mut PixelSegment>,
    ) -> Result<()> {
        if let Some(reason) = self.closed() {
            return Err(Error::Unavailable(reason));
        }
        // A timed-out write may have reached the encoder. Once a send
        // starts, only the encoder knows when every TP rank has mapped it.
        if let Some(pixels) = &mut segment {
            pixels.path.disable_cleanup(true);
        }
        let result = self.send(0, frames).await;
        if let Err(error) = &result {
            if let Some(pixels) = segment.filter(|_| unsent(error)) {
                pixels.path.disable_cleanup(false);
            }
            self.close(StreamError::Transport(error.to_string()));
        }
        result
    }
}

pub(super) async fn watch_inputs(shared: Arc<Shared>, limit: Duration) {
    let inputs = shared.inputs.as_ref().expect("encoder");
    while shared.closed().is_none() {
        tokio::time::sleep(limit.min(Duration::from_secs(1))).await;
        let mut overdue = Vec::new();
        {
            let state = lock(&inputs.state);
            for (&ticket, entry) in &state.entries {
                match entry.progress {
                    Progress::Sent(at) if at.elapsed() >= limit => overdue.push(ticket),
                    Progress::WithdrawalSent(at) if at.elapsed() >= limit => {
                        shared.close(StreamError::Transport(
                            "encoder input release timed out after withdrawal".into(),
                        ));
                        return;
                    }
                    _ => {}
                }
            }
        }
        if !overdue.is_empty() {
            shared.withdraw_inputs(overdue);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_missing_router_peer_returns_the_segment_to_the_client() {
        let inputs = Inputs::new(EncoderCapacity { items: 1, bytes: 8 });
        let client = EngineClient {
            shared: Arc::new(crate::client::tests::shared(Some(inputs))),
            tasks: Vec::new(),
        };
        let mut reservation = client.try_reserve_inputs(&[8]).unwrap();
        let (name, file) = reservation.create_shm(8).unwrap();
        let path = std::path::Path::new("/dev/shm").join(name);
        drop(file);
        let result = client
            .shared
            .send_input(
                envelope(REQ_TYPE_ENCODE_TRACKED, reservation.tickets.start),
                reservation.segments.first_mut(),
            )
            .await;
        drop(reservation);
        assert!(matches!(
            result,
            Err(Error::Zmq(zeromq::ZmqError::Other(_)))
        ));
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn a_withdrawal_waiting_for_the_writer_cannot_time_out() {
        let inputs = Inputs::new(EncoderCapacity { items: 1, bytes: 8 });
        let shared = Arc::new(crate::client::tests::shared(Some(inputs)));
        let inputs = shared.inputs.as_ref().unwrap();
        let client = EngineClient {
            shared: shared.clone(),
            tasks: Vec::new(),
        };
        let reservation = client.try_reserve_inputs(&[8]).unwrap();
        let ticket = reservation.tickets.start;
        {
            let mut state = lock(&inputs.state);
            state.entries.get_mut(&ticket).unwrap().progress = Progress::Sent(Instant::now());
        }

        // Another upload owns the socket for several release intervals.
        let writer = inputs.writer.lock().await;
        shared.withdraw_inputs([ticket]);
        let limit = Duration::from_millis(10);
        assert!(
            tokio::time::timeout(limit * 5, watch_inputs(shared.clone(), limit))
                .await
                .is_err()
        );
        assert_eq!(client.pending_inputs(), Some((1, 8)));

        // The original input can retire before the withdrawal goes out.
        let engine_index = shared.first_engine_index;
        inputs.release(
            EncodeInputsReleased {
                engine_index,
                tickets: vec![ticket],
            },
            engine_index,
        );
        drop(writer);
        // Let the queued withdrawal observe the receipt.
        let _writer = inputs.writer.lock().await;
        assert!(client.try_reserve_inputs(&[8]).is_ok());
    }
}
