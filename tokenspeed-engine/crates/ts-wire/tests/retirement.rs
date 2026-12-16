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

//! Retirement protocol fixtures exercise the public decoder and preserve caller identity.

use ts_wire::{
    decode_frames, encode_frames, EngineCoreReadyResponse, EngineOutput, EngineRequest,
    SamplingParams, TokenizedGenerateReqInput, Value,
};

fn retired_record() -> Value {
    Value::Array(vec![
        Value::from("RequestRetired"),
        Value::from("r1"),
        Value::from("attempt-1"),
        Value::from(7_i64),
        Value::from("engine-incarnation"),
        Value::from(0_i64),
        Value::Array(vec![Value::from(0_i64), Value::from(1_i64)]),
        Value::from("cancelled"),
        Value::Array(vec![
            Value::from("RetirementResources"),
            Value::from(0_i64),
            Value::from(0_i64),
            Value::from(0_i64),
            Value::from(0_i64),
            Value::from(0_i64),
        ]),
        Value::Nil,
        Value::from(123_i64),
        Value::Array(Vec::new()),
    ])
}

#[test]
fn a_request_retirement_receipt_round_trips_the_engine_output_route() {
    let frames = encode_frames(&retired_record());
    let decoded = EngineOutput::from_frames(&frames)
        .expect("a requested native retirement receipt must have an output route");
    assert_eq!(
        decoded.to_frames(),
        frames,
        "native retirement identity changed in transit"
    );
}

#[test]
fn a_generate_request_does_not_silently_discard_its_retirement_nonce() {
    let request = TokenizedGenerateReqInput::new("r1", SamplingParams::default());
    let original = encode_frames(&request);
    let Value::Array(mut fields) = decode_frames::<Value>(&original).unwrap() else {
        panic!("tagged generate request");
    };
    // Main owns the prefix, including return_full_vocab_topk; Ready adds
    // generation, deadline, route, nonce, then the optional session.
    fields.truncate(34);
    fields.push(Value::from("attempt-1"));
    fields.push(Value::Nil); // The optional session extension follows the nonce.
    let payload = encode_frames(&Value::Array(fields));
    let mut frames = vec![EngineRequest::Add(Box::new(request)).to_frames()[0].clone()];
    frames.extend(payload);
    let decoded = EngineRequest::from_frames(&frames).unwrap();
    assert_eq!(
        decoded.to_frames(),
        frames,
        "caller-supplied retirement nonce was discarded"
    );
}

#[test]
fn a_retirement_capable_registration_preserves_its_process_identity() {
    let mut ready = EngineCoreReadyResponse::default();
    ready.declare_scheduler();
    let Value::Map(mut fields) = decode_frames::<Value>(&encode_frames(&ready)).unwrap() else {
        panic!("registration map");
    };
    fields.retain(|(key, _)| !matches!(key, Value::Str(name) if name == "retirement_instance_id" || name == "retirement_version" || name == "retirement_ranks"));
    fields.push((
        Value::from("retirement_instance_id"),
        Value::from("engine-incarnation"),
    ));
    fields.push((Value::from("retirement_version"), Value::from(1_i64)));
    fields.push((
        Value::from("retirement_ranks"),
        Value::Array(vec![Value::from(0_i64), Value::from(1_i64)]),
    ));
    let frames = encode_frames(&Value::Map(fields));
    let decoded: EngineCoreReadyResponse = decode_frames(&frames).unwrap();
    assert_eq!(
        encode_frames(&decoded),
        frames,
        "registered retirement incarnation/version was discarded"
    );
}

#[test]
fn a_source_certificate_cannot_hide_an_unretired_or_mismatched_preparation() {
    let fixture = include_str!("fixtures/request_retired.hex");
    let bytes = (0..fixture.trim().len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&fixture.trim()[index..index + 2], 16).unwrap())
        .collect::<Vec<_>>();
    let frames = vec![bytes::Bytes::from(bytes)];
    let EngineOutput::Retired(receipt) = EngineOutput::from_frames(&frames).unwrap() else {
        panic!("request retirement route");
    };
    assert!(receipt.is_valid());
    let mut duplicate = receipt.clone();
    duplicate
        .retired_preparations
        .push(duplicate.retired_preparations[0].clone());
    assert!(!duplicate.is_valid());
    let mut wrong_generation = receipt.clone();
    wrong_generation.retired_preparations[1]
        .lease
        .request_generation += 1;
    assert!(!wrong_generation.is_valid());
    let mut wrong_source = receipt.clone();
    wrong_source.retired_preparations[0].lease.landing_id = "old-source".into();
    assert!(!wrong_source.is_valid());
    let mut unknown_dma = receipt.clone();
    let ts_wire::PreparationDisposition::NativeRetired(proof) =
        &mut unknown_dma.retired_preparations[1].disposition
    else {
        panic!("native preparation proof");
    };
    proof.remaining.transfers = 1;
    assert!(!unknown_dma.is_valid());
    let mut wrong_target = receipt;
    let ts_wire::PreparationDisposition::NoAllocation(proof) =
        &mut wrong_target.retired_preparations[0].disposition
    else {
        panic!("non-allocation proof");
    };
    proof.observer_id = "other-target".into();
    assert!(!wrong_target.is_valid());
}

#[test]
fn quiescence_requires_a_sealed_epoch_and_zero_actual_owners() {
    use ts_wire::{
        PreparationDisposition, PreparationLeaseId, PreparationQuiescent, PreparationRetiredProof,
        RetirementResources,
    };
    let lease = PreparationLeaseId {
        rid: "r".into(),
        request_generation: 1,
        landing_id: "source".into(),
        residency_id: 2,
        ready_generation: 3,
        target_id: "target".into(),
        query_epoch: 8,
        deadline_unix_ms: 1000,
    };
    let mut proof = PreparationQuiescent {
        observer_id: "target".into(),
        replica_ranks: vec![0, 1],
        closed_query_epoch: 8,
        remaining: RetirementResources::default(),
        observed_at_unix_ms: 123,
    };
    let record = |proof| PreparationRetiredProof {
        lease: lease.clone(),
        disposition: PreparationDisposition::Quiescent(proof),
    };
    let valid = record(proof.clone());
    assert!(valid.is_valid());
    assert_eq!(
        ts_wire::decode_frames::<PreparationRetiredProof>(&encode_frames(&valid)).unwrap(),
        valid
    );
    proof.closed_query_epoch = 7;
    assert!(!record(proof.clone()).is_valid());
    proof.closed_query_epoch = 8;
    proof.remaining.reservations = 1;
    assert!(!record(proof.clone()).is_valid());
    proof.remaining.reservations = 0;
    proof.replica_ranks = vec![1, 0];
    assert!(!record(proof.clone()).is_valid());
    proof.replica_ranks = vec![0, 1];
    proof.observer_id = "old-target".into();
    assert!(!record(proof).is_valid());
}

#[test]
fn a_request_without_the_session_extension_keeps_its_exact_supplied_nonce() {
    let request = TokenizedGenerateReqInput::new("r1", SamplingParams::default());
    let Value::Array(mut fields) = decode_frames::<Value>(&encode_frames(&request)).unwrap() else {
        panic!("tagged generate request");
    };
    fields.truncate(34);
    fields.push(Value::from("old-caller-nonce"));
    let mut frames = vec![EngineRequest::Add(Box::new(request)).to_frames()[0].clone()];
    frames.extend(encode_frames(&Value::Array(fields)));
    let EngineRequest::Add(decoded) = EngineRequest::from_frames(&frames).unwrap() else {
        panic!("ordinary Add required");
    };
    assert_eq!(
        decoded.retirement_nonce.as_deref(),
        Some("old-caller-nonce")
    );
    assert!(decoded.admission_session.is_none());
    let current = EngineRequest::Add(decoded).to_frames();
    let EngineRequest::Add(roundtrip) = EngineRequest::from_frames(&current).unwrap() else {
        panic!("ordinary Add required");
    };
    assert_eq!(
        roundtrip.retirement_nonce.as_deref(),
        Some("old-caller-nonce")
    );
}
