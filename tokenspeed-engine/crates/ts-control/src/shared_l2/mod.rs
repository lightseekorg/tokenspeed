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

//! A shared L2 pool as the loop sees it: the rank's client of the pool's
//! owner, and what the loop keeps about the work it handed the client
//! (`docs/design/event-loop.md`).
//!
//! With a pool, the scheduler's Host tier is a proxy of one Host L2 that
//! every prefill rank shares: an owner process keeps its index and provider
//! processes its bytes. The C++ scheduler decides what to ask the pool and
//! what to write to it; the client ([`PoolClient`]) talks to the owner. The
//! loop only relays. Before a plan, the waiting prompts not looked up yet
//! ask the owner in one request, which the round waits for
//! ([`Pool::lookup`]). During a forward the client can also look up one
//! batch asynchronously. Admission supersedes any unconsumed reply, whose
//! pins still need releasing. A plan's shared L2 ops go to the client when the
//! plan is dispatched, and the client carries them out on threads of its
//! own. At the head of every round the loop asks the client for the writes
//! it finished and for a failure it stored ([`Pool::poll_writes`]).
//!
//! The client of a serving rank is [`client::RankClient`]: it speaks the
//! owner's wire ([`wire`]) and copies between the rank's Device blocks and
//! the providers' pages ([`geometry`]). Its loads ([`load`]) are handed
//! over by the data plane's forward thread, not by the loop.
//!
//! The owner's side is [`owner`]: the serving loop of the owner's process,
//! which no rank runs.
//!
//! A failure of the client or of the owner ends serving, as a failed
//! load-back does; a miss is an answer of the owner that names no page. A
//! load from the pool that failed lets its forward go over pages it never
//! filled: the client holds that failure, and the loop asks for it when the
//! forward has landed, before it commits it ([`Pool::forward_landed`]). The
//! client answers one rank, so the pool needs a replica of one member
//! (attention TP 1).

pub mod client;
pub mod geometry;
pub mod load;
pub mod owner;
pub mod wire;

use std::{
    collections::{HashMap, VecDeque},
    panic::{self, AssertUnwindSafe},
    sync::{mpsc, OnceLock},
    thread,
};

use ts_scheduler::{
    CacheEvent, CacheEventKind, ExecutionPlan, SharedL2AnswerView, SharedL2LookupView,
    SharedL2OpKind, SharedL2OpView, SharedL2ProxyBlockView,
};

/// The pool's client or its owner failed; serving cannot continue.
#[derive(Debug, thiserror::Error)]
#[error("shared L2 pool client: {0}")]
pub struct PoolError(pub String);

/// The first failure of the rank's pool work on the client's own threads: a
/// load's, a write's or a notice's. The rank's engine is to stop on it.
#[derive(Debug, Default)]
pub struct FailureLatch(OnceLock<String>);

impl FailureLatch {
    /// Keep `error`, unless a failure is kept already.
    pub fn record(&self, error: PoolError) {
        let _ = self.0.set(error.0);
    }

    /// Fails once a failure is kept, at this call and at every later one;
    /// never waits.
    pub fn check(&self) -> Result<(), PoolError> {
        match self.0.get() {
            Some(error) => Err(PoolError(error.clone())),
            None => Ok(()),
        }
    }
}

/// Run `work` of one of the client's threads. A panic in it is the work's
/// failure, named after the thread: it takes the path a failure takes, so
/// the engine stops on it, and the thread goes on to what is queued behind.
fn panic_as_failure<T>(work: impl FnOnce() -> Result<T, PoolError>) -> Result<T, PoolError> {
    panic::catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        // A panic's message is a `&str` or a `String`.
        let message = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("no message");
        Err(PoolError(format!(
            "the shared L2 thread {} panicked: {message}",
            thread::current().name().unwrap_or("unnamed")
        )))
    })
}

/// A batch issued during a forward. Only the control thread decides whether
/// its reply can still reach the scheduler.
struct ProvisionalLookup {
    reply: mpsc::Receiver<Result<ProvisionalAnswers, PoolError>>,
    on_reply: ReplyAction,
}

enum ReplyAction {
    // A request reusing an ID after dispatch has a higher admission ID.
    ApplyToScheduler { max_admission_id: u64 },
    ReleaseTicketsOnly,
}

/// The worker's end of one provisional lookup.
pub struct LookupReplySender(mpsc::Sender<Result<ProvisionalAnswers, PoolError>>);

/// Owns the tickets while Control can still discard a provisional reply.
pub(crate) struct ProvisionalAnswers {
    answers: Vec<SharedL2AnswerView>,
    release: Box<dyn Fn(u64) + Send>,
}

impl ProvisionalAnswers {
    fn retain_live(&mut self, is_live: impl Fn(&str) -> bool) {
        self.answers.retain(|answer| {
            let live = is_live(&answer.request_id);
            if !live && answer.ticket != 0 {
                (self.release)(answer.ticket);
            }
            live
        });
    }

    /// Hand off the live batch without releasing its tickets in `Drop`.
    pub(crate) fn into_answers(mut self) -> Vec<SharedL2AnswerView> {
        std::mem::take(&mut self.answers)
    }
}

impl Drop for ProvisionalAnswers {
    fn drop(&mut self) {
        for answer in &self.answers {
            if answer.ticket != 0 {
                (self.release)(answer.ticket);
            }
        }
    }
}

impl ProvisionalLookup {
    /// One channel per batch keeps late replies distinct even across rid reuse.
    fn pair(max_admission_id: u64) -> (Self, LookupReplySender) {
        let (send, reply) = mpsc::channel();
        (
            Self {
                reply,
                on_reply: ReplyAction::ApplyToScheduler { max_admission_id },
            },
            LookupReplySender(send),
        )
    }
}

impl LookupReplySender {
    /// `release` queues a notice for each unclaimed ticket. It must neither
    /// wait for the owner nor panic, including during shutdown.
    pub fn send(
        self,
        result: Result<Vec<SharedL2AnswerView>, PoolError>,
        release: impl Fn(u64) + Send + 'static,
    ) {
        let _ = self.0.send(result.map(|answers| ProvisionalAnswers {
            answers,
            release: Box::new(release),
        }));
    }
}

/// The rank's client of the pool's owner. Only `lookup` waits for the owner.
pub trait PoolClient {
    /// Ask the owner about `lookups` in one request and wait for its reply:
    /// one answer per lookup, in order. A miss is an answer without pages;
    /// a request the owner did not answer, or answered with an error, fails.
    fn lookup(
        &mut self,
        lookups: &[SharedL2LookupView],
    ) -> Result<Vec<SharedL2AnswerView>, PoolError>;

    /// Hand one batch to the lookup worker without waiting for a reply.
    fn submit_provisional_lookup(
        &mut self,
        batch: Vec<SharedL2LookupView>,
        reply: LookupReplySender,
    ) -> Result<(), PoolError>;

    /// The ids of the writes finished since the last poll; never waits.
    /// Fails once a load from the pool, a write or a notice to the owner (a
    /// release, a touch, a ping) has failed.
    fn poll_writes(&mut self) -> Result<Vec<u32>, PoolError>;

    /// The proxy Host blocks a round's answers created, each with the pool
    /// page a load-back from it reads; before the plan that may plan that
    /// load.
    fn map_proxy_blocks(&mut self, proxy_blocks: &[SharedL2ProxyBlockView]);

    /// Shared L2 ops: writes to start, and releases and touches to tell the
    /// owner. A write can arrive later than independent operations if
    /// its source is still being filled ([`Pool::dispatch`]).
    fn submit(&mut self, ops: &[SharedL2OpView]) -> Result<(), PoolError>;

    /// Fails once a load from the pool, a write or a notice has failed;
    /// never waits. A load's failure is there before the forward that waited
    /// on the load is let go.
    fn check_failure(&self) -> Result<(), PoolError>;
}

/// A plan's writes, withheld until the forwards that were in flight when the
/// plan was made have landed.
struct WithheldWrites {
    /// The forwards that must still land first.
    forwards_to_land: usize,
    writes: Vec<SharedL2OpView>,
}

/// The rank's pool client, its provisional lookup and its writes in flight.
pub struct Pool {
    client: Box<dyn PoolClient + Send>,
    provisional_lookup: Option<ProvisionalLookup>,
    /// Writes the client has not finished.
    open_writes: Vec<u32>,
    /// Writes not handed to the client yet, in plan order.
    withheld_writes: VecDeque<WithheldWrites>,
    /// (cache group, Device block) -> release fence for an in-place update.
    retiring_pages: HashMap<(u32, i32), u64>,
    /// The scheduler holds the sources until the eventual client ACK.
    waiting_for_replay: Vec<SharedL2OpView>,
}

impl Pool {
    /// The pool behind `client`, with nothing in flight.
    pub fn new(client: Box<dyn PoolClient + Send>) -> Self {
        Self {
            client,
            provisional_lookup: None,
            open_writes: Vec::new(),
            withheld_writes: VecDeque::new(),
            retiring_pages: HashMap::new(),
            waiting_for_replay: Vec::new(),
        }
    }

    /// Ask the owner about the lookups the scheduler handed out, in one
    /// request, and wait for the answers: the client returns one per lookup,
    /// in order.
    pub fn lookup(
        &mut self,
        lookups: &[SharedL2LookupView],
    ) -> Result<Vec<SharedL2AnswerView>, PoolError> {
        self.client.lookup(lookups)
    }

    /// A superseded batch still occupies the slot until its reply is polled.
    pub fn has_provisional_lookup(&self) -> bool {
        self.provisional_lookup.is_some()
    }

    /// Submit one provisional batch without waiting for the owner.
    /// Keep the last admission ID assigned at dispatch local to this batch.
    ///
    /// # Panics
    /// Panics if the previous batch still occupies the slot.
    pub fn submit_provisional_lookup(
        &mut self,
        batch: Vec<SharedL2LookupView>,
        max_admission_id: u64,
    ) -> Result<(), PoolError> {
        assert!(self.provisional_lookup.is_none());
        let (pending, reply) = ProvisionalLookup::pair(max_admission_id);
        self.client.submit_provisional_lookup(batch, reply)?;
        self.provisional_lookup = Some(pending);
        Ok(())
    }

    /// Supersede even a reply already in the channel. Keep the slot until
    /// the worker returns so slow replies cannot accumulate across rounds.
    pub fn invalidate_provisional_lookup(&mut self) {
        if let Some(pending) = &mut self.provisional_lookup {
            pending.on_reply = ReplyAction::ReleaseTicketsOnly;
        }
    }

    /// Take a ready reply without blocking. The caller supplies the current
    /// admission ID of each live request and applies the returned answers.
    /// Superseded batches still report RPC errors.
    pub(crate) fn poll_provisional_lookup(
        &mut self,
        active_admission: impl Fn(&str) -> Option<u64>,
    ) -> Result<Option<ProvisionalAnswers>, PoolError> {
        let Some(pending) = &self.provisional_lookup else {
            return Ok(None);
        };
        let result = match pending.reply.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(PoolError("the shared L2 lookup worker stopped".into()))
            }
        };
        let pending = self.provisional_lookup.take().unwrap();
        let mut reply = result?;
        let ReplyAction::ApplyToScheduler { max_admission_id } = pending.on_reply else {
            return Ok(None);
        };
        reply.retain_live(|rid| active_admission(rid).is_some_and(|id| id <= max_admission_id));
        Ok((!reply.answers.is_empty()).then_some(reply))
    }

    /// The scheduler applied a round's answers: the proxy blocks they
    /// created go to the client.
    pub fn map_proxy_blocks(&mut self, proxy_blocks: &[SharedL2ProxyBlockView]) {
        self.client.map_proxy_blocks(proxy_blocks);
    }

    /// Writes not finished: the loop is not idle while there are any.
    pub fn open_writes(&self) -> usize {
        self.open_writes.len()
    }

    /// The acknowledgments of the writes the client finished since the last
    /// call, for the head of every round. The client is asked whether or not
    /// a write is in flight: its poll also raises the failure a load from
    /// the pool, a write or a notice stored, a failed ping of an idle rank
    /// among them.
    pub fn poll_writes(&mut self) -> Result<Vec<CacheEvent>, PoolError> {
        let finished = self.client.poll_writes()?;
        self.open_writes.retain(|id| !finished.contains(id));
        Ok(finished
            .into_iter()
            .map(|op_id| CacheEvent {
                kind: CacheEventKind::SharedL2WriteDone,
                op_id,
            })
            .collect())
    }

    /// Hand `plan`'s shared L2 ops to the client; none waits for the owner.
    /// Returns whether the plan had any.
    ///
    /// A write is withheld while a forward dispatched before the plan is
    /// not committed (`forwards_in_flight` of them). The scheduler starts a
    /// publication's write in the plan after its chunk's, whether or not the
    /// chunk's forward landed, and the client reads the Device blocks over
    /// RDMA, which nothing orders behind the device's streams: the forward
    /// may still be filling them. [`Pool::forward_landed`] lets the
    /// writes go.
    pub fn dispatch(
        &mut self,
        plan: &ExecutionPlan,
        forwards_in_flight: usize,
    ) -> Result<bool, PoolError> {
        self.dispatch_ops(plan.shared_l2_ops(), forwards_in_flight)
    }

    /// Record the live sources before Finish can replace or free their tables.
    pub(crate) fn retire_state_pages(
        &mut self,
        pages: impl Iterator<Item = (u32, i32)>,
        fence: u64,
    ) {
        self.retiring_pages.extend(pages.map(|page| (page, fence)));
    }

    pub(crate) fn replay_retired(&mut self, completed: u64) -> Result<(), PoolError> {
        self.retiring_pages.retain(|_, fence| *fence > completed);
        let writes = std::mem::take(&mut self.waiting_for_replay);
        self.submit_ready(writes)
    }

    /// A finishing request's writes need no wait for unrelated forwards.
    pub(crate) fn dispatch_early_writes(
        &mut self,
        writes: Vec<SharedL2OpView>,
    ) -> Result<(), PoolError> {
        self.dispatch_ops(writes, 0)?;
        Ok(())
    }

    fn dispatch_ops(
        &mut self,
        mut ops: Vec<SharedL2OpView>,
        forwards_in_flight: usize,
    ) -> Result<bool, PoolError> {
        if ops.is_empty() {
            return Ok(false);
        }
        self.open_writes.extend(
            ops.iter()
                .filter(|op| op.kind == SharedL2OpKind::Write)
                .map(|op| op.op_id),
        );
        if forwards_in_flight > 0 {
            let (writes, rest): (Vec<_>, Vec<_>) = ops
                .into_iter()
                .partition(|op| op.kind == SharedL2OpKind::Write);
            if !writes.is_empty() {
                self.withheld_writes.push_back(WithheldWrites {
                    forwards_to_land: forwards_in_flight,
                    writes,
                });
            }
            ops = rest;
        }
        self.submit_ready(ops)?;
        Ok(true)
    }

    // A finished request can publish early or in a later plan if the pool
    // was full. Both paths must order RDMA after replay materializes State.
    // A write has one op ID and one ACK for all its source pins. A retiring
    // State block holds the entire write, including any ready KV blocks.
    fn submit_ready(&mut self, mut ops: Vec<SharedL2OpView>) -> Result<(), PoolError> {
        if !self.retiring_pages.is_empty() {
            let (held, ready): (Vec<_>, Vec<_>) = ops.into_iter().partition(|op| {
                op.kind == SharedL2OpKind::Write
                    && op.keys.iter().zip(&op.device_blocks).any(|(key, block)| {
                        self.retiring_pages.contains_key(&(key.group_id, *block))
                    })
            });
            self.waiting_for_replay.extend(held);
            ops = ready;
        }
        if !ops.is_empty() {
            self.client.submit(&ops)?;
        }
        Ok(())
    }

    /// A dispatched forward landed and is about to be committed. A load
    /// that failed let it go over pages it never filled, and the client has
    /// that failure by now: it ends serving here, before the forward's
    /// results are committed and before a write of the pages it computed
    /// starts. Otherwise the writes that waited for the forward, and for no
    /// later one, go to the client.
    pub fn forward_landed(&mut self) -> Result<(), PoolError> {
        self.client.check_failure()?;
        for withheld in &mut self.withheld_writes {
            withheld.forwards_to_land -= 1;
        }
        // A plan's forwards in flight are also in flight for the plans
        // before it: the batches are released in plan order.
        while self
            .withheld_writes
            .front()
            .is_some_and(|withheld| withheld.forwards_to_land == 0)
        {
            let withheld = self.withheld_writes.pop_front().expect("checked above");
            self.submit_ready(withheld.writes)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod testing;

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    /// A client that records the proxy blocks it is given.
    #[derive(Default)]
    struct Recorder {
        mapped: Arc<Mutex<Vec<usize>>>,
        reply: Arc<Mutex<Option<LookupReplySender>>>,
    }

    impl PoolClient for Recorder {
        fn submit_provisional_lookup(
            &mut self,
            _: Vec<SharedL2LookupView>,
            reply: LookupReplySender,
        ) -> Result<(), PoolError> {
            *self.reply.lock().unwrap() = Some(reply);
            Ok(())
        }

        fn lookup(
            &mut self,
            _: &[SharedL2LookupView],
        ) -> Result<Vec<SharedL2AnswerView>, PoolError> {
            Ok(Vec::new())
        }

        fn poll_writes(&mut self) -> Result<Vec<u32>, PoolError> {
            Ok(Vec::new())
        }

        fn map_proxy_blocks(&mut self, proxy_blocks: &[SharedL2ProxyBlockView]) {
            self.mapped.lock().unwrap().push(proxy_blocks.len());
        }

        fn submit(&mut self, _: &[SharedL2OpView]) -> Result<(), PoolError> {
            Ok(())
        }

        fn check_failure(&self) -> Result<(), PoolError> {
            Ok(())
        }
    }

    fn queued_provisional_hit() -> (Pool, mpsc::Receiver<u64>) {
        let client = Recorder::default();
        let reply = client.reply.clone();
        let mut pool = Pool::new(Box::new(client));
        pool.submit_provisional_lookup(vec![testing::lookup("old", &testing::PROMPT)], 1)
            .unwrap();
        let hit = SharedL2AnswerView {
            request_id: "old".into(),
            ticket: 17,
            num_tokens: 5,
            kv_tokens: 5,
            tail_tokens: 1,
            tail_hash: "1-2-3-4-5".into(),
            keys: testing::prompt_keys(&testing::PROMPT).2,
            buckets: vec![0; 3],
            pool_pages: vec![3, 4, 8],
        };
        let (send, released) = mpsc::channel();
        reply
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .send(Ok(vec![hit]), move |ticket| {
                let _ = send.send(ticket);
            });
        assert!(released.try_recv().is_err());
        (pool, released)
    }

    #[test]
    fn a_queued_hit_is_unpinned_once_on_takeover_or_receiver_drop() {
        for takeover in [true, false] {
            let (mut pool, released) = queued_provisional_hit();
            if takeover {
                pool.invalidate_provisional_lookup();
                assert!(pool.poll_provisional_lookup(|_| Some(1)).unwrap().is_none());
                assert!(!pool.has_provisional_lookup());
            }
            drop(pool);
            assert_eq!(released.try_iter().collect::<Vec<_>>(), [17]);
        }
    }

    #[test]
    fn a_batch_without_live_requests_returns_no_answers() {
        let (mut pool, released) = queued_provisional_hit();
        assert!(pool.poll_provisional_lookup(|_| None).unwrap().is_none());
        assert!(!pool.has_provisional_lookup());
        assert_eq!(released.try_iter().collect::<Vec<_>>(), [17]);
    }

    #[test]
    fn a_panic_while_filtering_releases_the_provisional_hit() {
        let (mut pool, released) = queued_provisional_hit();
        let failed = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = pool.poll_provisional_lookup(|_| panic!("failed to check the request"));
        }));
        assert!(failed.is_err());
        assert_eq!(released.try_iter().collect::<Vec<_>>(), [17]);
    }

    #[test]
    fn a_disconnected_worker_fails_the_poll_even_after_takeover() {
        let client = Recorder::default();
        let reply = client.reply.clone();
        let mut pool = Pool::new(Box::new(client));
        pool.submit_provisional_lookup(vec![testing::lookup("old", &testing::PROMPT)], 1)
            .unwrap();
        drop(reply.lock().unwrap().take());
        pool.invalidate_provisional_lookup();
        assert!(pool.poll_provisional_lookup(|_| Some(1)).is_err());
        assert!(!pool.has_provisional_lookup());
    }

    #[test]
    fn a_hits_proxy_blocks_go_to_the_client() {
        let client = Recorder::default();
        let mapped = client.mapped.clone();
        let mut pool = Pool::new(Box::new(client));
        let proxy_block = SharedL2ProxyBlockView {
            group_id: 0,
            host_block: 3,
            bucket: 0,
            pool_page: 9,
        };
        pool.map_proxy_blocks(&[proxy_block, proxy_block]);
        assert_eq!(*mapped.lock().unwrap(), [2]);
    }
}
