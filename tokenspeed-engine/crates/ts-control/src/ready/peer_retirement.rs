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

//! A positive control-plane fence before a native peer closes its endpoint.
//! Membership and transport acknowledgements never release resource owners.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{Address, Node};

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Control {
    Draining,
    Quiescent,
    Closing,
    Closed,
    NeedsCleanup,
    Challenge(u64),
    Present(u64),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Action {
    pub(super) address: Address,
    pub(super) recipient: Option<String>,
    pub(super) control: Control,
}

impl Action {
    fn addressed(node: &Node, control: Control) -> Self {
        Self {
            address: node.address.clone(),
            recipient: Some(node.instance.clone()),
            control,
        }
    }
}

struct Candidate {
    node: Node,
    challenge: u64,
    remote_draining: bool,
    confirmed: bool,
    challenge_sent: bool,
}

struct Peer {
    // Configured addresses exist before discovery. Absence of a first frame
    // cannot prove that the remote endpoint has stopped sending.
    node: Option<Node>,
    previous: Option<Node>,
    remote_draining: bool,
    remote_quiescent: bool,
    remote_closing: bool,
    intent_sent: bool,
    intent_attempted: bool,
    quiescence_sent: bool,
    quiescence_attempted: bool,
    closing_sent: bool,
    closing_attempted: bool,
    acknowledged: bool,
    ack_queued_round: Option<u64>,
    ack_written: bool,
    candidate: Option<Candidate>,
    retry_reply: Option<Action>,
    retry_not_before_ms: u64,
}

impl Peer {
    fn new(node: Option<Node>) -> Self {
        Self {
            node,
            previous: None,
            remote_draining: false,
            remote_quiescent: false,
            remote_closing: false,
            intent_sent: false,
            intent_attempted: false,
            quiescence_sent: false,
            quiescence_attempted: false,
            closing_sent: false,
            closing_attempted: false,
            acknowledged: false,
            ack_queued_round: None,
            ack_written: false,
            candidate: None,
            retry_reply: None,
            retry_not_before_ms: 0,
        }
    }

    fn action(&self, address: &Address, control: Control) -> Action {
        Action {
            address: address.clone(),
            recipient: self.node.as_ref().map(|node| node.instance.clone()),
            control,
        }
    }

    fn final_ack_queued(&self) -> bool {
        self.ack_queued_round.is_some()
    }

    fn endpoint_sealed(&self) -> bool {
        self.final_ack_queued() || (self.closing_sent && self.acknowledged)
    }
}

pub(super) struct Peers {
    peers: BTreeMap<Address, Peer>,
    draining: bool,
    round: u64,
    last_outgoing_round: u64,
    next_challenge: u64,
    pending: BTreeSet<Address>,
}

impl Peers {
    /// The caller excludes its own address. Keep unresolved configured peers
    /// in the fence; a successful unaddressed Draining still needs a real reply.
    pub(super) fn new(addresses: Vec<Address>) -> Self {
        Self {
            peers: addresses
                .into_iter()
                .map(|address| (address, Peer::new(None)))
                .collect(),
            draining: false,
            round: 0,
            last_outgoing_round: 0,
            next_challenge: 0,
            pending: BTreeSet::new(),
        }
    }

    pub(super) fn begin_drain(&mut self) {
        self.draining = true;
    }

    pub(super) fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.peers.values().filter_map(|peer| peer.node.as_ref())
    }

    pub(super) fn current(&self, address: &Address) -> Option<&Node> {
        self.peers.get(address).and_then(|peer| peer.node.as_ref())
    }

    pub(super) fn available(&self, address: &Address) -> bool {
        !self.draining
            && self.peers.get(address).is_some_and(|peer| {
                !peer.remote_draining && !peer.intent_sent && !peer.remote_closing
            })
    }

    /// Quiescent stops new work, while existing preparation proofs and cancels
    /// can still settle. Closing seals both paths until an explicit cleanup NACK.
    pub(super) fn ordinary_messages_allowed(&self, node: &Node, is_cleanup: bool) -> bool {
        self.peers.get(&node.address).is_some_and(|peer| {
            peer.node.as_ref() == Some(node)
                && !peer.final_ack_queued()
                && !peer.closing_sent
                && !peer.remote_closing
                && (is_cleanup || (!peer.quiescence_sent && !peer.remote_quiescent))
        })
    }

    /// A fresh incarnation must answer a challenge, then wait for the old
    /// incarnation's actual resource and I/O owners. Cache the valid response
    /// if it arrives before those owners have retired.
    pub(super) fn observe(
        &mut self,
        node: &Node,
        remote_intent: bool,
    ) -> Result<(bool, Option<Action>)> {
        if node.instance.is_empty()
            || node.replica_ranks.is_empty()
            || !node.replica_ranks.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err("invalid peer incarnation or rank roster");
        }
        let peer = self
            .peers
            .get_mut(&node.address)
            .ok_or("unconfigured peer control address")?;
        let Some(current) = &peer.node else {
            peer.node = Some(node.clone());
            if !peer.endpoint_sealed() {
                peer.remote_draining |= remote_intent;
            }
            return Ok((true, None));
        };
        if current == node {
            if !peer.endpoint_sealed() {
                peer.remote_draining |= remote_intent;
            }
            return Ok((true, None));
        }
        if peer
            .previous
            .as_ref()
            .is_some_and(|previous| previous.instance == node.instance)
        {
            if peer.previous.as_ref() != Some(node) {
                return Err("retired peer changed its rank roster");
            }
            return Ok((false, None));
        }
        if current.instance == node.instance {
            return Err("peer changed its rank roster within one incarnation");
        }
        if let Some(candidate) = &mut peer.candidate {
            if candidate.node == *node {
                candidate.remote_draining |= remote_intent;
                return Ok((false, None));
            }
            if candidate.node.instance == node.instance {
                return Err("candidate changed its rank roster within one incarnation");
            }
            // One candidate per configured address bounds replay state. Do not
            // replace a positively identified candidate still waiting for owners.
            if candidate.confirmed {
                return Ok((false, None));
            }
        }
        self.next_challenge = self
            .next_challenge
            .checked_add(1)
            .ok_or("peer discovery generation exhausted")?;
        peer.candidate = Some(Candidate {
            node: node.clone(),
            challenge: self.next_challenge,
            remote_draining: remote_intent,
            confirmed: false,
            challenge_sent: true,
        });
        Ok((
            false,
            Some(Action::addressed(
                node,
                Control::Challenge(self.next_challenge),
            )),
        ))
    }

    pub(super) fn confirm(&mut self, node: &Node, challenge: u64, previous_idle: bool) -> bool {
        let Some(peer) = self.peers.get_mut(&node.address) else {
            return false;
        };
        let Some(candidate) = &mut peer.candidate else {
            return false;
        };
        if candidate.node != *node || candidate.challenge != challenge {
            return false;
        }
        candidate.confirmed = true;
        if !previous_idle || self.pending.contains(&node.address) {
            return false;
        }
        Self::commit_candidate(peer);
        true
    }

    fn commit_candidate(peer: &mut Peer) {
        let candidate = peer.candidate.take().expect("validated peer candidate");
        let previous = peer.node.take();
        *peer = Peer::new(Some(candidate.node));
        peer.previous = previous;
        peer.remote_draining = candidate.remote_draining;
    }

    pub(super) fn receive(
        &mut self,
        node: &Node,
        message: Control,
        resources_idle: bool,
    ) -> Result<Option<Action>> {
        let peer = self
            .peers
            .get_mut(&node.address)
            .ok_or("unconfigured peer retirement sender")?;
        if let Control::Challenge(challenge) = message {
            if peer.endpoint_sealed() && peer.node.as_ref() == Some(node) {
                return Ok(None);
            }
            return Ok(Some(Action::addressed(node, Control::Present(challenge))));
        }
        if peer.node.as_ref() != Some(node) {
            return Err("peer retirement incarnation mismatch");
        }
        match message {
            Control::Draining => {
                if !peer.endpoint_sealed() {
                    peer.remote_draining = true;
                }
            }
            Control::Quiescent => {
                if peer.endpoint_sealed() {
                    return Ok(None);
                }
                if !peer.intent_attempted {
                    return Err("peer quiesced without our drain intent");
                }
                // A write error can follow remote consumption. The exact peer's
                // positive response proves the attempted step reached it.
                peer.intent_sent = true;
                peer.remote_quiescent = true;
            }
            Control::Closing => {
                // Once a terminal ACK could reach the remote endpoint, it may
                // exit. Replayed Closing cannot cause another socket write.
                if peer.endpoint_sealed() {
                    return Ok(None);
                }
                if !peer.quiescence_attempted || !resources_idle {
                    peer.quiescence_sent = false;
                    peer.quiescence_attempted = false;
                    peer.remote_closing = false;
                    return Ok(Some(Action::addressed(node, Control::NeedsCleanup)));
                }
                peer.quiescence_sent = true;
                peer.remote_closing = true;
                if peer
                    .retry_reply
                    .as_ref()
                    .is_some_and(|action| matches!(&action.control, Control::NeedsCleanup))
                {
                    peer.retry_reply = None;
                }
            }
            Control::Closed => {
                if !peer.closing_attempted {
                    return Err("peer acknowledged an unrequested endpoint close");
                }
                peer.closing_sent = true;
                peer.acknowledged = true;
            }
            Control::NeedsCleanup => {
                if peer.endpoint_sealed() {
                    return Err("peer requested cleanup after a terminal endpoint acknowledgement");
                }
                if !peer.closing_sent {
                    // A duplicated NACK can arrive before the next attempt.
                    if !peer.intent_attempted {
                        return Err("peer requested cleanup without a close intent");
                    }
                }
                peer.closing_sent = false;
                peer.closing_attempted = false;
                peer.acknowledged = false;
                peer.remote_quiescent = false;
                peer.remote_closing = false;
                peer.quiescence_sent = false;
                peer.quiescence_attempted = false;
            }
            Control::Present(_) => return Err("unexpected peer discovery response"),
            Control::Challenge(_) => unreachable!(),
        }
        Ok(None)
    }

    /// The input predicates and real I/O outcomes are agreed on every native
    /// rank before this deterministic book plans any outgoing control.
    pub(super) fn poll(
        &mut self,
        elapsed_ms: u64,
        own_idle: bool,
        idle: &BTreeSet<Address>,
        pending: BTreeSet<Address>,
    ) -> Result<Vec<Action>> {
        self.round = self
            .round
            .checked_add(1)
            .ok_or("peer retirement round exhausted")?;
        self.pending = pending;
        let mut actions = Vec::new();
        for (address, peer) in &mut self.peers {
            if self.pending.contains(address) {
                continue;
            }
            if peer
                .candidate
                .as_ref()
                .is_some_and(|candidate| candidate.confirmed)
                && idle.contains(address)
            {
                Self::commit_candidate(peer);
            }
            // Failed control I/O is retried from the leader's shared monotonic
            // clock, not on every idle scheduler round. Waiting never seals a
            // peer or releases its outstanding resource owners.
            if elapsed_ms < peer.retry_not_before_ms {
                continue;
            }
            // Discovery for a new incarnation is independent of the old
            // incarnation's terminal ACK. Only new-recipient retries may cross
            // that fence; old cleanup controls must never be written again.
            if let Some(candidate) = &mut peer.candidate {
                if !candidate.confirmed && !candidate.challenge_sent {
                    candidate.challenge_sent = true;
                    actions.push(Action::addressed(
                        &candidate.node,
                        Control::Challenge(candidate.challenge),
                    ));
                }
            }
            if let Some(action) = peer.retry_reply.take() {
                let current = peer.node.as_ref().map(|node| node.instance.as_str());
                if !peer.endpoint_sealed() || action.recipient.as_deref() != current {
                    actions.push(action);
                }
            }
            if peer.final_ack_queued() {
                continue;
            }
            if peer.remote_closing {
                if idle.contains(address) {
                    peer.ack_queued_round = Some(self.round);
                    actions.push(peer.action(address, Control::Closed));
                }
                continue;
            }
            if peer.endpoint_sealed() {
                continue;
            }
            if self.draining && !peer.intent_sent {
                peer.intent_sent = true;
                peer.intent_attempted = true;
                actions.push(peer.action(address, Control::Draining));
            }
            // An unresolved configured address can receive unaddressed intent,
            // but it cannot send us an attributable close acknowledgement yet.
            if peer.node.is_none() {
                continue;
            }
            if peer.remote_draining && !peer.quiescence_sent && idle.contains(address) {
                peer.quiescence_sent = true;
                peer.quiescence_attempted = true;
                actions.push(peer.action(address, Control::Quiescent));
            }
            if self.draining && own_idle && peer.remote_quiescent && !peer.closing_sent {
                peer.closing_sent = true;
                peer.closing_attempted = true;
                actions.push(peer.action(address, Control::Closing));
            }
        }
        Ok(actions)
    }

    /// The caller invokes this after any actual enqueue in this round, including
    /// controls emitted while consuming input. A stale pending snapshot cannot
    /// turn a newly queued write into an idle endpoint in the same round.
    pub(super) fn note_outgoing(&mut self) {
        self.last_outgoing_round = self.round;
    }

    pub(super) fn is_idle(&self) -> bool {
        !self.draining
            || (self.last_outgoing_round < self.round
                && self.peers.iter().all(|(address, peer)| {
                    peer.node.is_some()
                        && !self.pending.contains(address)
                        && (peer.closing_sent || peer.remote_closing)
                        && (!peer.closing_sent || peer.acknowledged)
                        && (!peer.remote_closing
                            || (peer.ack_written
                                && peer
                                    .ack_queued_round
                                    .is_some_and(|round| round < self.round)))
                        && peer.retry_reply.is_none()
                        && peer.candidate.is_none()
                }))
    }

    pub(super) fn needs_progress(&self) -> bool {
        (self.draining && !self.is_idle())
            || self.peers.values().any(|peer| {
                (peer.remote_draining && !peer.ack_written)
                    || peer.retry_reply.is_some()
                    || peer.candidate.is_some()
            })
    }

    pub(super) fn enqueue_failed(&mut self, elapsed_ms: u64, action: &Action) {
        self.io_result(
            elapsed_ms,
            action,
            Err("peer control enqueue failed".to_owned()),
        );
    }

    /// Only the real socket task may report success. Dropping a queued job or
    /// reaching a zero in-flight count is not evidence that Closed was written.
    pub(super) fn io_result(
        &mut self,
        elapsed_ms: u64,
        action: &Action,
        result: std::result::Result<(), String>,
    ) {
        let Some(peer) = self.peers.get_mut(&action.address) else {
            return;
        };
        if let Control::Challenge(challenge) = &action.control {
            if let Some(candidate) = &mut peer.candidate {
                if candidate.challenge == *challenge
                    && action.recipient.as_deref() == Some(candidate.node.instance.as_str())
                    && result.is_err()
                {
                    candidate.challenge_sent = false;
                    peer.retry_not_before_ms = elapsed_ms.saturating_add(100);
                }
            }
            return;
        }
        let current = peer.node.as_ref().map(|node| node.instance.as_str());
        if !matches!(&action.control, Control::Present(_))
            && action.recipient.is_some()
            && action.recipient.as_deref() != current
        {
            return;
        }
        if result.is_ok() {
            if matches!(&action.control, Control::Closed) && peer.final_ack_queued() {
                peer.ack_written = true;
            }
            return;
        }
        peer.retry_not_before_ms = elapsed_ms.saturating_add(100);
        match &action.control {
            Control::Draining if !peer.remote_quiescent => peer.intent_sent = false,
            Control::Quiescent if !peer.remote_closing => peer.quiescence_sent = false,
            Control::Closing if !peer.acknowledged => peer.closing_sent = false,
            Control::Closed => {
                peer.ack_queued_round = None;
                peer.ack_written = false;
            }
            Control::NeedsCleanup if !peer.endpoint_sealed() => {
                peer.retry_reply = Some(action.clone());
            }
            Control::Present(_)
                if !peer.endpoint_sealed() || action.recipient.as_deref() != current =>
            {
                peer.retry_reply = Some(action.clone());
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(instance: &str) -> Node {
        Node {
            instance: instance.into(),
            address: ("worker".into(), 2),
            replica_ranks: vec![0, 1],
        }
    }

    fn peers(peer: &Node) -> Peers {
        Peers::new(vec![peer.address.clone()])
    }

    fn idle(peer: &Node) -> BTreeSet<Address> {
        BTreeSet::from([peer.address.clone()])
    }

    fn one(actions: Vec<Action>, expected: Control) -> Action {
        assert_eq!(
            actions.len(),
            1,
            "expected exactly one peer-control action: {actions:?}"
        );
        let action = actions.into_iter().next().unwrap();
        assert_eq!(action.control, expected);
        action
    }

    fn passive_ack(peers: &mut Peers, peer: &Node) -> Action {
        peers.observe(peer, false).unwrap();
        peers.receive(peer, Control::Draining, true).unwrap();
        let quiescent = one(
            peers
                .poll(1000, true, &idle(peer), BTreeSet::new())
                .unwrap(),
            Control::Quiescent,
        );
        peers.io_result(0, &quiescent, Ok(()));
        peers.receive(peer, Control::Closing, true).unwrap();
        peers.begin_drain();
        one(
            peers
                .poll(1000, true, &idle(peer), BTreeSet::new())
                .unwrap(),
            Control::Closed,
        )
    }

    #[test]
    fn configured_but_unresolved_peer_requires_a_real_positive_close() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.begin_drain();
        assert!(!peers.is_idle());
        let intent = one(
            peers
                .poll(1000, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        assert!(
            intent.recipient.is_none(),
            "first drain intent discovers the configured incarnation"
        );
        peers.io_result(0, &intent, Ok(()));
        peers
            .poll(1000, true, &BTreeSet::new(), BTreeSet::new())
            .unwrap();
        assert!(
            !peers.is_idle(),
            "a written discovery request is not a remote acknowledgement"
        );
        peers.observe(&peer, false).unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        let close = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        assert_eq!(close.recipient.as_deref(), Some("peer"));
        peers.io_result(0, &close, Ok(()));
        assert!(!peers.is_idle());
        peers.receive(&peer, Control::Closed, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
    }

    #[test]
    fn a_sent_final_ack_without_a_positive_io_result_cannot_complete_drain() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        let ack = passive_ack(&mut peers, &peer);
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(
            !peers.is_idle(),
            "queue lifetime ending without a successful write is not an ACK"
        );
        peers.io_result(0, &ack, Err("injected socket failure".into()));
        assert!(!peers.is_idle());
        let retry = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closed,
        );
        peers.io_result(0, &retry, Ok(()));
        assert!(
            !peers.is_idle(),
            "a successfully written ACK still needs the next round"
        );
        peers.poll(1000, true, &idle(&peer), idle(&peer)).unwrap();
        assert!(
            !peers.is_idle(),
            "another actual queued message still holds the endpoint"
        );
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
        assert!(peers
            .receive(&peer, Control::Closing, true)
            .unwrap()
            .is_none());
        assert!(peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn simultaneous_close_needs_both_received_and_written_acknowledgements() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, true).unwrap();
        peers.begin_drain();
        let actions = peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert_eq!(
            actions
                .iter()
                .map(|action| action.control.clone())
                .collect::<Vec<_>>(),
            vec![Control::Draining, Control::Quiescent]
        );
        for action in actions {
            peers.io_result(0, &action, Ok(()));
        }
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        let closing = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        peers.io_result(0, &closing, Ok(()));
        peers.receive(&peer, Control::Closing, true).unwrap();
        let ack = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closed,
        );
        peers.receive(&peer, Control::Closed, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(
            !peers.is_idle(),
            "the remote ACK cannot stand in for this side's write"
        );
        peers.io_result(0, &ack, Ok(()));
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
    }

    #[test]
    fn a_positive_incarnation_proof_received_while_busy_is_not_lost() {
        let old = node("old");
        let new = node("new");
        let mut peers = peers(&old);
        peers.observe(&old, false).unwrap();
        let (_, Some(challenge)) = peers.observe(&new, true).unwrap() else {
            panic!("no challenge")
        };
        let Control::Challenge(value) = challenge.control else {
            panic!("no discovery challenge")
        };
        assert!(!peers.confirm(&new, value + 1, true));
        assert!(!peers.confirm(&new, value, false));
        assert_eq!(peers.current(&old.address), Some(&old));
        peers.poll(1000, true, &idle(&old), idle(&old)).unwrap();
        assert_eq!(
            peers.current(&old.address),
            Some(&old),
            "old socket owners still pin membership"
        );
        let actions = peers
            .poll(1000, true, &idle(&old), BTreeSet::new())
            .unwrap();
        assert_eq!(peers.current(&old.address), Some(&new));
        assert!(
            !peers.available(&new.address),
            "new incarnation's positive drain intent survives replacement"
        );
        assert_eq!(
            one(actions, Control::Quiescent).recipient.as_deref(),
            Some("new")
        );
    }

    #[test]
    fn closing_while_cleanup_is_pending_requests_progress_instead_of_aborting() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.receive(&peer, Control::Draining, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(!peers.ordinary_messages_allowed(&peer, false));
        assert!(peers.ordinary_messages_allowed(&peer, true));
        let nack = peers
            .receive(&peer, Control::Closing, false)
            .unwrap()
            .unwrap();
        assert_eq!(nack.control, Control::NeedsCleanup);
        assert!(peers.ordinary_messages_allowed(&peer, true));
        assert!(peers
            .poll(1000, false, &BTreeSet::new(), BTreeSet::new())
            .unwrap()
            .is_empty());
        let quiescent = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Quiescent,
        );
        peers.io_result(0, &quiescent, Ok(()));
        assert!(peers
            .receive(&peer, Control::Closing, true)
            .unwrap()
            .is_none());
        assert!(!peers.ordinary_messages_allowed(&peer, true));
    }

    #[test]
    fn a_cleanup_nack_reopens_the_source_until_a_fresh_quiescent_notice() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.begin_drain();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(!peers.ordinary_messages_allowed(&peer, true));
        peers.receive(&peer, Control::NeedsCleanup, true).unwrap();
        assert!(peers.ordinary_messages_allowed(&peer, true));
        assert!(peers
            .poll(1000, false, &BTreeSet::new(), BTreeSet::new())
            .unwrap()
            .is_empty());
        assert!(!peers.is_idle());
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
    }

    #[test]
    fn quiescent_preserves_cleanup_in_both_directions_until_closing() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, true).unwrap();
        peers.begin_drain();
        peers
            .poll(1000, false, &idle(&peer), BTreeSet::new())
            .unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        assert!(!peers.ordinary_messages_allowed(&peer, false));
        assert!(
            peers.ordinary_messages_allowed(&peer, true),
            "Revoke, Released and Confirmed must cross both Quiescent notices"
        );
        assert!(peers
            .poll(1000, false, &BTreeSet::new(), BTreeSet::new())
            .unwrap()
            .is_empty());
        assert!(
            !peers.is_idle(),
            "unretired source preparation still prevents closing"
        );
        one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        assert!(!peers.ordinary_messages_allowed(&peer, true));
    }

    #[test]
    fn final_ack_queue_seals_cleanup_and_duplicate_writes() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        let ack = passive_ack(&mut peers, &peer);
        assert!(!peers.ordinary_messages_allowed(&peer, true));
        assert!(peers
            .receive(&peer, Control::Challenge(7), true)
            .unwrap()
            .is_none());
        assert!(peers
            .receive(&peer, Control::Closing, true)
            .unwrap()
            .is_none());
        assert!(peers.receive(&peer, Control::NeedsCleanup, true).is_err());
        peers.io_result(0, &ack, Ok(()));
        assert!(peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap()
            .is_empty());
        assert!(peers.is_idle());
    }

    #[test]
    fn any_control_enqueued_this_round_prevents_an_idle_result_from_a_stale_snapshot() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        let ack = passive_ack(&mut peers, &peer);
        peers.io_result(0, &ack, Ok(()));
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
        peers.note_outgoing();
        assert!(!peers.is_idle());
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
    }

    #[test]
    fn configured_discovery_and_close_actions_retry_real_io_failures() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.begin_drain();
        let intent = one(
            peers
                .poll(1000, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.enqueue_failed(0, &intent);
        let intent = one(
            peers
                .poll(1000, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.io_result(0, &intent, Err("connect refused".into()));
        one(
            peers
                .poll(1000, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.observe(&peer, false).unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        let close = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        peers.io_result(0, &close, Err("socket reset".into()));
        assert!(!peers.is_idle());
        one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
    }

    #[test]
    fn an_unconfirmed_or_old_incarnation_cannot_supply_the_close_proof() {
        let old = node("old");
        let new = node("new");
        let mut peers = peers(&old);
        let ack = passive_ack(&mut peers, &old);
        peers.io_result(0, &ack, Ok(()));
        peers
            .poll(1000, true, &idle(&old), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
        let (_, Some(challenge)) = peers.observe(&new, false).unwrap() else {
            panic!("no challenge")
        };
        assert!(
            !peers.is_idle(),
            "a new incarnation cannot be omitted while discovery is in flight"
        );
        let Control::Challenge(value) = challenge.control else {
            unreachable!()
        };
        assert!(peers.receive(&new, Control::Closed, true).is_err());
        assert!(!peers.confirm(&new, value + 1, true));
        assert!(peers.confirm(&new, value, true));
        peers.io_result(0, &ack, Ok(()));
        assert!(
            !peers.is_idle(),
            "the previous incarnation's real write is not this incarnation's ACK"
        );
        let intent = one(
            peers
                .poll(1000, true, &idle(&new), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        assert_eq!(intent.recipient.as_deref(), Some("new"));
    }

    #[test]
    fn a_peer_cannot_change_its_replica_roster_within_an_incarnation() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        let mut changed = peer.clone();
        changed.replica_ranks = vec![0, 1, 2];
        assert!(peers.observe(&changed, false).is_err());
        let mut candidate = node("new");
        peers.observe(&candidate, false).unwrap();
        candidate.replica_ranks = vec![0, 2];
        assert!(peers.observe(&candidate, false).is_err());
        assert_eq!(peers.current(&peer.address), Some(&peer));
    }

    #[test]
    fn failed_incarnation_challenge_can_be_retried_without_changing_the_candidate() {
        let old = node("old");
        let new = node("new");
        let mut peers = peers(&old);
        peers.observe(&old, false).unwrap();
        let (_, Some(challenge)) = peers.observe(&new, false).unwrap() else {
            panic!("no challenge")
        };
        peers.io_result(0, &challenge, Err("injected challenge send failure".into()));
        let retry = peers
            .poll(1000, true, &idle(&old), BTreeSet::new())
            .unwrap();
        assert_eq!(retry.len(), 1);
        assert_eq!(retry[0].control, challenge.control);
        assert_eq!(retry[0].recipient, challenge.recipient);
        let Control::Challenge(value) = challenge.control else {
            unreachable!()
        };
        assert!(peers.confirm(&new, value, true));
        assert_eq!(peers.current(&old.address), Some(&new));
        let (known, action) = peers.observe(&old, false).unwrap();
        assert!(
            !known && action.is_none(),
            "a directly retired incarnation cannot reopen membership"
        );
        assert_eq!(peers.current(&old.address), Some(&new));
    }

    #[test]
    fn failed_cleanup_nack_delivery_is_retained_for_a_later_poll() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.receive(&peer, Control::Draining, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        let nack = peers
            .receive(&peer, Control::Closing, false)
            .unwrap()
            .unwrap();
        peers.io_result(0, &nack, Err("injected NACK write failure".into()));
        assert!(peers.needs_progress());
        let retry = one(
            peers
                .poll(1000, false, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::NeedsCleanup,
        );
        assert_eq!(retry.recipient, nack.recipient);
    }

    #[test]
    fn a_new_candidate_challenge_retries_after_the_old_endpoint_ack_was_queued() {
        let old = node("old");
        let new = node("new");
        let mut peers = peers(&old);
        let ack = passive_ack(&mut peers, &old);
        peers.io_result(0, &ack, Ok(()));
        peers
            .poll(1000, true, &idle(&old), BTreeSet::new())
            .unwrap();
        let (_, Some(challenge)) = peers.observe(&new, false).unwrap() else {
            panic!("no challenge")
        };
        peers.io_result(
            0,
            &challenge,
            Err("injected new incarnation send failure".into()),
        );
        let retry = peers
            .poll(1000, true, &idle(&old), BTreeSet::new())
            .unwrap();
        assert_eq!(
            retry.len(),
            1,
            "new incarnation discovery must not be sealed by the old endpoint ACK"
        );
        assert_eq!(retry[0].control, challenge.control);
        assert_eq!(retry[0].recipient.as_deref(), Some("new"));
        assert!(!peers.is_idle());
    }

    #[test]
    fn a_positive_quiescent_response_survives_an_ambiguous_drain_send_failure() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.begin_drain();
        let intent = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.io_result(
            0,
            &intent,
            Err("write failed after remote consumption".into()),
        );
        assert!(
            peers.receive(&peer, Control::Quiescent, true).is_ok(),
            "the exact remote response proves its drain intent was consumed"
        );
        one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
    }

    #[test]
    fn a_positive_closed_response_survives_an_ambiguous_closing_send_failure() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.begin_drain();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        let close = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        peers.io_result(
            0,
            &close,
            Err("write failed after remote consumption".into()),
        );
        assert!(
            peers.receive(&peer, Control::Closed, true).is_ok(),
            "the exact remote ACK proves its Closing was consumed"
        );
        assert!(peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap()
            .is_empty());
        assert!(peers.is_idle());
    }

    #[test]
    fn a_positive_closing_response_survives_an_ambiguous_quiescent_send_failure() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.receive(&peer, Control::Draining, true).unwrap();
        let quiescent = one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Quiescent,
        );
        peers.io_result(
            0,
            &quiescent,
            Err("write failed after remote consumption".into()),
        );
        assert!(
            peers
                .receive(&peer, Control::Closing, true)
                .unwrap()
                .is_none(),
            "a matching Closing after attempted Q plus actual idle needs no cleanup NACK"
        );
        one(
            peers
                .poll(1000, true, &idle(&peer), BTreeSet::new())
                .unwrap(),
            Control::Closed,
        );
    }

    #[test]
    fn a_completed_active_close_does_not_reply_to_late_controls_for_the_retired_endpoint() {
        let peer = node("peer");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.begin_drain();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        peers.receive(&peer, Control::Quiescent, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        peers.receive(&peer, Control::Closed, true).unwrap();
        peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap();
        assert!(peers.is_idle());
        assert!(
            peers
                .receive(&peer, Control::Challenge(91), true)
                .unwrap()
                .is_none(),
            "a peer allowed to exit must not receive another reply"
        );
        peers.observe(&peer, true).unwrap();
        peers.receive(&peer, Control::Draining, true).unwrap();
        assert!(peers
            .poll(1000, true, &idle(&peer), BTreeSet::new())
            .unwrap()
            .is_empty());
        assert!(peers.is_idle());
    }
    #[test]
    fn failed_peer_control_does_not_retry_on_every_scheduler_round() {
        let peer = node("unreachable");
        let mut peers = peers(&peer);
        peers.observe(&peer, false).unwrap();
        peers.begin_drain();
        let intent = one(
            peers
                .poll(0, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.io_result(0, &intent, Err("connection refused".into()));
        for elapsed_ms in (0..100).chain(std::iter::repeat_n(99, 900)) {
            assert!(
                peers
                    .poll(elapsed_ms, true, &BTreeSet::new(), BTreeSet::new())
                    .unwrap()
                    .is_empty(),
                "failed socket writes must wait for a bounded retry interval, never spin per round"
            );
            assert!(
                !peers.is_idle(),
                "retry delay cannot replace a real peer retirement proof"
            );
        }
        let retry = one(
            peers
                .poll(100, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        peers.io_result(100, &retry, Err("connection refused".into()));
        assert!(peers
            .poll(199, true, &BTreeSet::new(), BTreeSet::new())
            .unwrap()
            .is_empty());
        one(
            peers
                .poll(200, true, &BTreeSet::new(), BTreeSet::new())
                .unwrap(),
            Control::Draining,
        );
        assert!(!peers.is_idle());
    }

    #[test]
    fn failed_peer_retry_does_not_delay_another_healthy_peer() {
        let failed = node("failed");
        let mut healthy = node("healthy");
        healthy.address.1 += 1;
        let mut peers = Peers::new(vec![failed.address.clone(), healthy.address.clone()]);
        peers.observe(&failed, false).unwrap();
        peers.observe(&healthy, false).unwrap();
        peers.begin_drain();
        let actions = peers
            .poll(0, false, &BTreeSet::new(), BTreeSet::new())
            .unwrap();
        assert_eq!(actions.len(), 2);
        let action = actions
            .iter()
            .find(|action| action.address == failed.address)
            .unwrap();
        peers.io_result(0, action, Err("connection refused".into()));
        peers.receive(&healthy, Control::Quiescent, true).unwrap();
        let closing = one(
            peers
                .poll(1, true, &idle(&healthy), BTreeSet::new())
                .unwrap(),
            Control::Closing,
        );
        assert_eq!(closing.recipient.as_deref(), Some("healthy"));
        assert!(!peers.is_idle());
    }
}
