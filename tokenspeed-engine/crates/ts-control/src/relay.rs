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

//! One round's frontend messages as the attention-TP group's first member
//! relays them to the others: the messages' own wire frames, and whether
//! the first member is stopping. Every member's reports (the L3 tier's, peer
//! sharing's) ride the same exchange ([`join`]), so a round agrees on all of
//! them in one collective.

use bytes::Bytes;
use ts_wire::EngineRequest;

use crate::codec::{Reader, Writer};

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
    encode_round(stop, messages, &[])
}

pub(crate) fn encode_round(
    stop: bool,
    messages: &[EngineRequest],
    decisions: &[ts_pd::readiness::Decision],
) -> Vec<u8> {
    let mut out = Writer::new();
    out.flag(stop);
    out.count(messages.len());
    for message in messages {
        let frames = message.to_frames();
        out.count(frames.len());
        for frame in &frames {
            out.bytes(frame);
        }
    }
    if decisions.is_empty() {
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
    out.finish()
}

/// The first member's stop request and messages.
pub fn decode(payload: &[u8]) -> Result<(bool, Vec<EngineRequest>), RelayError> {
    let (stop, messages, decisions) = decode_round(payload)?;
    if !decisions.is_empty() {
        return Err(RelayError::Truncated);
    }
    Ok((stop, messages))
}

type RoundPayload = (bool, Vec<EngineRequest>, Vec<ts_pd::readiness::Decision>);
pub(crate) fn decode_round(payload: &[u8]) -> Result<RoundPayload, RelayError> {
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
    reader.finish(()).ok_or(RelayError::Truncated)?;
    Ok((stop, messages, decisions))
}

/// Engine-private probe commands accompany the ordinary frontend/EPD relay.
pub(crate) fn encode_internal_round(
    stop: bool,
    messages: &[EngineRequest],
    decisions: &[ts_pd::readiness::Decision],
    internal: &[u8],
) -> Vec<u8> {
    join(
        &encode_round(stop, messages, decisions),
        &[internal.to_vec()],
    )
}

type InternalRoundPayload<'a> = (
    bool,
    Vec<EngineRequest>,
    Vec<ts_pd::readiness::Decision>,
    &'a [u8],
);

pub(crate) fn decode_internal_round(
    payload: &[u8],
) -> Result<InternalRoundPayload<'_>, RelayError> {
    let (payload, parts) = split(payload)?;
    let [internal] = parts.as_slice() else {
        return Err(RelayError::Truncated);
    };
    let (stop, messages, decisions) = decode_round(payload)?;
    Ok((stop, messages, decisions, internal))
}

/// One member's part of a round's exchange: the relay payload (the first
/// member's; the others send none) and its reports, in an order every member
/// shares.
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
        let (stop, relayed, results) =
            decode_round(&encode_round(true, &messages, &decisions)).unwrap();
        assert_eq!(decisions, results);
        assert!(stop);
        assert_eq!(relayed, messages);
        assert_eq!(
            decode_round(&encode_round(false, &[], &[])).unwrap(),
            (false, Vec::new(), Vec::new())
        );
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
