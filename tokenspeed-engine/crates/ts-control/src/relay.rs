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

//! The first replica member relays frontend messages, EPD decisions and
//! its stop flag. A completion decision can carry inputs for immediate
//! service or for the next round. Members gather fresh storage, peer and
//! replay reports when consuming the inputs. [`join`] carries both in one
//! exchange when inputs have yet to be relayed.

use bytes::Bytes;
use ts_wire::EngineRequest;

use crate::{
    codec::{Reader, Writer},
    forward_health::Command,
};

/// A relay that does not decode.
#[derive(Debug, thiserror::Error)]
pub enum RelayError {
    /// The payload is cut short.
    #[error("the relayed messages are cut short")]
    Truncated,
    /// A relayed message did not decode.
    #[error("a relayed message: {0}")]
    Wire(#[from] ts_wire::Error),
}

/// The relay payload.
pub fn encode(stop: bool, messages: &[EngineRequest]) -> Vec<u8> {
    encode_round(Writer::new(), stop, messages, &[], None)
}

/// Frontend input from the first replica member. Even an empty batch
/// belongs to exactly one feedback point.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct RoundInputs {
    pub stop: bool,
    pub health: Option<Command>,
    pub messages: Vec<EngineRequest>,
    pub decisions: Vec<ts_pd::readiness::Decision>,
    /// Local to the frontend owner, including across a read-ahead commit.
    pub claims: crate::image_shm::Claims,
}

impl RoundInputs {
    pub fn local(
        stop: bool,
        mut messages: Vec<EngineRequest>,
        decisions: Vec<ts_pd::readiness::Decision>,
        image_shm_claim: bool,
    ) -> Self {
        // Relay the same names or the same refusal to all readers. Only the
        // first replica member owns the links until the group attaches.
        let claims = crate::image_shm::claim_images(&mut messages, image_shm_claim);
        Self {
            stop,
            messages,
            decisions,
            claims,
            health: None,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        encode_round(
            Writer::new(),
            self.stop,
            &self.messages,
            &self.decisions,
            self.health,
        )
    }
}

/// The commit decision is consumed immediately. Only the inputs can
/// cross a round boundary. Intermediate commits carry no inputs.
#[derive(Debug, PartialEq)]
pub(crate) enum ForwardWaitAction {
    ServiceInputs(RoundInputs),
    Commit,
    CommitWithNextInputs(RoundInputs),
}

impl ForwardWaitAction {
    const SERVICE_INPUTS: u8 = 0;
    const COMMIT: u8 = 1;
    const COMMIT_WITH_NEXT_INPUTS: u8 = 2;

    pub fn encode(&self) -> Vec<u8> {
        let (tag, inputs) = match self {
            Self::ServiceInputs(inputs) => (Self::SERVICE_INPUTS, inputs),
            Self::Commit => return vec![Self::COMMIT],
            Self::CommitWithNextInputs(inputs) => (Self::COMMIT_WITH_NEXT_INPUTS, inputs),
        };
        let mut out = Writer::new();
        out.u8(tag);
        encode_round(
            out,
            inputs.stop,
            &inputs.messages,
            &inputs.decisions,
            inputs.health,
        )
    }

    pub fn decode(payload: &[u8]) -> Result<Self, RelayError> {
        match payload {
            [Self::SERVICE_INPUTS, rest @ ..] => Ok(Self::ServiceInputs(decode_round(rest)?)),
            [Self::COMMIT] => Ok(Self::Commit),
            [Self::COMMIT_WITH_NEXT_INPUTS, rest @ ..] => {
                Ok(Self::CommitWithNextInputs(decode_round(rest)?))
            }
            _ => Err(RelayError::Truncated),
        }
    }
}

fn encode_round(
    mut out: Writer,
    stop: bool,
    messages: &[EngineRequest],
    decisions: &[ts_pd::readiness::Decision],
    health: Option<Command>,
) -> Vec<u8> {
    out.flag(stop);
    out.count(messages.len());
    for message in messages {
        let frames = message.to_frames();
        out.count(frames.len());
        for frame in &frames {
            out.bytes(frame);
        }
    }
    if decisions.is_empty() && health.is_none() {
        return out.finish();
    }
    out.count(decisions.len());
    for (id, room, outcome) in decisions {
        out.u64(*id);
        out.u64(*room);
        out.flag(outcome.is_ok());
        out.bytes(match outcome {
            Ok(s) | Err(s) => s.as_bytes(),
        });
    }
    if let Some(command) = health {
        // Private command, length-prefixed just like other relay fields.
        match command {
            Command::Cancel { id } => {
                out.count(9);
                out.u8(2);
                out.u64(id);
            }
            Command::Start { id, epoch } | Command::Liveness { id, epoch } => {
                out.count(17);
                out.u8(if matches!(command, Command::Start { .. }) {
                    1
                } else {
                    3
                });
                out.u64(id);
                out.u64(epoch);
            }
        }
    }
    out.finish()
}

/// The first member's stop request and messages.
pub fn decode(payload: &[u8]) -> Result<(bool, Vec<EngineRequest>), RelayError> {
    let inputs = decode_round(payload)?;
    if !inputs.decisions.is_empty() {
        return Err(RelayError::Truncated);
    }
    Ok((inputs.stop, inputs.messages))
}

pub(crate) fn decode_round(payload: &[u8]) -> Result<RoundInputs, RelayError> {
    let mut reader = Reader::new(payload);
    let stop = reader.flag().ok_or(RelayError::Truncated)?;
    let count = reader.count().ok_or(RelayError::Truncated)?;
    let mut messages = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let num_frames = reader.count().ok_or(RelayError::Truncated)?;
        let frames = (0..num_frames)
            .map(|_| reader.bytes().map(Bytes::copy_from_slice))
            .collect::<Option<Vec<_>>>()
            .ok_or(RelayError::Truncated)?;
        messages.push(EngineRequest::from_frames(&frames)?);
    }
    let count = if reader.is_empty() {
        0
    } else {
        reader.count().ok_or(RelayError::Truncated)?
    };
    let mut decisions = Vec::with_capacity(count.min(128));
    for _ in 0..count {
        let id = reader.u64().ok_or(RelayError::Truncated)?;
        let room = reader.u64().ok_or(RelayError::Truncated)?;
        let ready = reader.flag().ok_or(RelayError::Truncated)?;
        let text = std::str::from_utf8(reader.bytes().ok_or(RelayError::Truncated)?)
            .map_err(|_| RelayError::Truncated)?
            .to_owned();
        decisions.push((id, room, if ready { Ok(text) } else { Err(text) }));
    }
    let health = if reader.is_empty() {
        None
    } else {
        let mut command = Reader::new(reader.bytes().ok_or(RelayError::Truncated)?);
        let tag = command.u8().ok_or(RelayError::Truncated)?;
        let id = command.u64().ok_or(RelayError::Truncated)?;
        let decoded = match tag {
            1 => Command::Start {
                id,
                epoch: command.u64().ok_or(RelayError::Truncated)?,
            },
            2 => Command::Cancel { id },
            3 => Command::Liveness {
                id,
                epoch: command.u64().ok_or(RelayError::Truncated)?,
            },
            _ => return Err(RelayError::Truncated),
        };
        Some(command.finish(decoded).ok_or(RelayError::Truncated)?)
    };
    reader.finish(()).ok_or(RelayError::Truncated)?;
    Ok(RoundInputs {
        health,
        stop,
        messages,
        decisions,
        claims: Default::default(),
    })
}

/// One member's reports in common order, with the first member's relay
/// payload when the inputs have yet to be broadcast.
pub fn join(relay: &[u8], reports: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Writer::new();
    out.bytes(relay);
    out.count(reports.len());
    for report in reports {
        out.bytes(report);
    }
    out.finish()
}

/// What [`join`] put together.
pub fn split(payload: &[u8]) -> Result<(&[u8], Vec<&[u8]>), RelayError> {
    let mut reader = Reader::new(payload);
    let parts = (|| {
        let relay = reader.bytes()?;
        let count = reader.count()?;
        let reports = (0..count)
            .map(|_| reader.bytes())
            .collect::<Option<Vec<_>>>()?;
        reader.finish((relay, reports))
    })();
    parts.ok_or(RelayError::Truncated)
}

#[cfg(test)]
mod tests {
    use ts_wire::{SamplingParams, TokenizedGenerateReqInput};

    use super::*;

    #[test]
    fn messages_survive_the_relay() {
        let add = EngineRequest::Add(Box::new(TokenizedGenerateReqInput {
            input_ids: Some(vec![1, 2, 3]),
            ..TokenizedGenerateReqInput::new(
                "r1",
                SamplingParams {
                    max_new_tokens: Some(4),
                    ..Default::default()
                },
            )
        }));
        let abort = EngineRequest::Abort(vec!["r0".to_owned()]);
        let messages = vec![add, abort];
        let decisions = vec![(2, 4, Ok("route".into())), (3, 5, Err("failed".into()))];
        let inputs = RoundInputs::local(true, messages, decisions, false);
        assert_eq!(decode_round(&inputs.encode()).unwrap(), inputs);
        assert_eq!(
            decode_round(&encode(false, &[])).unwrap(),
            RoundInputs::default()
        );
        let action = ForwardWaitAction::CommitWithNextInputs(inputs);
        let encoded = action.encode();
        assert_eq!(ForwardWaitAction::decode(&encoded).unwrap(), action);
        // Losing the inputs must not turn this into a standalone commit.
        assert!(ForwardWaitAction::decode(&encoded[..1]).is_err());
    }

    #[test]
    fn a_commit_with_an_empty_batch_is_distinct_from_a_commit_without_inputs() {
        for action in [
            ForwardWaitAction::Commit,
            ForwardWaitAction::CommitWithNextInputs(RoundInputs::default()),
            ForwardWaitAction::ServiceInputs(RoundInputs::default()),
        ] {
            assert_eq!(ForwardWaitAction::decode(&action.encode()).unwrap(), action);
        }
        for malformed in [&[][..], &[0], &[3], &[1, 0]] {
            assert!(matches!(
                ForwardWaitAction::decode(malformed),
                Err(RelayError::Truncated)
            ));
        }
    }

    #[test]
    fn probe_commands_survive_normal_and_read_ahead_relays() {
        for command in [
            Command::Start { id: 3, epoch: 4 },
            Command::Liveness { id: 5, epoch: 6 },
            Command::Cancel { id: 7 },
        ] {
            let inputs = RoundInputs {
                health: Some(command),
                ..Default::default()
            };
            assert_eq!(decode_round(&inputs.encode()).unwrap(), inputs);
            let action = ForwardWaitAction::CommitWithNextInputs(inputs);
            let encoded = action.encode();
            assert_eq!(ForwardWaitAction::decode(&encoded).unwrap(), action);
            assert!(ForwardWaitAction::decode(&encoded[..encoded.len() - 1]).is_err());
        }
    }

    #[test]
    fn a_cut_payload_is_an_error() {
        let payload = encode(false, &[EngineRequest::Abort(vec!["r0".to_owned()])]);
        assert!(matches!(
            decode(&payload[..payload.len() - 1]),
            Err(RelayError::Truncated)
        ));
    }

    #[test]
    fn the_reports_ride_with_the_relay() {
        let relay = encode(true, &[EngineRequest::Abort(vec!["r0".to_owned()])]);
        let reports = vec![b"storage".to_vec(), b"peer".to_vec()];
        let joined = join(&relay, &reports);
        assert_eq!(
            split(&joined).unwrap(),
            (&relay[..], vec![&b"storage"[..], &b"peer"[..]])
        );
        // A member other than the first relays nothing.
        assert_eq!(
            split(&join(&[], &[Vec::new()])).unwrap(),
            (&[][..], vec![&[][..]])
        );
        assert!(matches!(
            split(&joined[..joined.len() - 1]),
            Err(RelayError::Truncated)
        ));
    }
}
