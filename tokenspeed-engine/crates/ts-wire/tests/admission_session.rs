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

//! Admission-session wire roundtrips and strict native proof validation.

use ts_wire::{
    AdmissionSealReply, AdmissionSealRequest, EngineOutput, EngineRequest, RequestAdmissionSession,
    RequestNotSubmitted, RetirementResources, decode_frames, encode_frames,
};

fn session() -> RequestAdmissionSession {
    RequestAdmissionSession {
        rid: "cancelled-before-admission".into(),
        request_generation: 37,
        retirement_nonce: "fe-attempt:decode".into(),
        deadline_unix_ms: 239_000,
    }
}

fn proof() -> RequestNotSubmitted {
    RequestNotSubmitted {
        session: session(),
        observer_id: "actual-native-incarnation".into(),
        producer_engine_index: 1,
        replica_ranks: vec![1, 3],
        closed_at_unix_ms: 100,
        remaining: RetirementResources::default(),
    }
}

#[test]
fn a_seal_and_its_real_proof_round_trip_separately_from_native_retirement() {
    let request = EngineRequest::SealAdmission(Box::new(AdmissionSealRequest {
        seal_id: "one-control-exchange".into(),
        session: session(),
    }));
    assert_eq!(
        EngineRequest::from_frames(&request.to_frames()).unwrap(),
        request
    );
    let reply = AdmissionSealReply {
        seal_id: "one-control-exchange".into(),
        session: session(),
        producer_engine_index: 1,
        not_submitted: Some(proof()),
        native_admission_id: None,
        error: None,
    };
    assert!(reply.is_valid());
    let output = EngineOutput::AdmissionSealed(Box::new(reply));
    assert_eq!(
        EngineOutput::from_frames(&output.to_frames()).unwrap(),
        output
    );
}

#[test]
fn a_not_submitted_proof_requires_every_resource_class_and_a_complete_rank_roster() {
    assert!(proof().is_valid());
    for remaining in [
        RetirementResources {
            requests: 1,
            ..Default::default()
        },
        RetirementResources {
            slots: 1,
            ..Default::default()
        },
        RetirementResources {
            reservations: 1,
            ..Default::default()
        },
        RetirementResources {
            writes: 1,
            ..Default::default()
        },
        RetirementResources {
            transfers: 1,
            ..Default::default()
        },
    ] {
        assert!(
            !RequestNotSubmitted {
                remaining,
                ..proof()
            }
            .is_valid()
        );
    }
    for replica_ranks in [vec![], vec![3, 1], vec![1, 1]] {
        assert!(
            !RequestNotSubmitted {
                replica_ranks,
                ..proof()
            }
            .is_valid()
        );
    }
    assert!(
        !RequestNotSubmitted {
            closed_at_unix_ms: 0,
            ..proof()
        }
        .is_valid()
    );
    assert!(
        !RequestNotSubmitted {
            observer_id: String::new(),
            ..proof()
        }
        .is_valid()
    );
}

#[test]
fn an_admitted_or_failed_seal_cannot_also_certify_no_submission() {
    let mut reply = AdmissionSealReply {
        seal_id: "seal".into(),
        session: session(),
        producer_engine_index: 1,
        not_submitted: Some(proof()),
        native_admission_id: Some(7),
        error: None,
    };
    assert!(!reply.is_valid());
    reply.not_submitted = None;
    assert!(reply.is_valid());
    reply.native_admission_id = Some(0);
    assert!(!reply.is_valid());
    reply.native_admission_id = None;
    assert!(!reply.is_valid());
    reply.error = Some("actual native owner could not be fenced".into());
    assert!(reply.is_valid());
    reply.not_submitted = Some(proof());
    assert!(!reply.is_valid());
}

#[test]
fn a_proof_cannot_change_its_enclosing_session_or_producing_engine() {
    let mut reply = AdmissionSealReply {
        seal_id: "seal".into(),
        session: session(),
        producer_engine_index: 1,
        not_submitted: Some(proof()),
        native_admission_id: None,
        error: None,
    };
    reply.session.request_generation += 1;
    assert!(!reply.is_valid());
    reply.session = session();
    reply.producer_engine_index = 0;
    assert!(!reply.is_valid());
    for invalid in [
        RequestAdmissionSession {
            rid: String::new(),
            ..session()
        },
        RequestAdmissionSession {
            request_generation: 0,
            ..session()
        },
        RequestAdmissionSession {
            retirement_nonce: String::new(),
            ..session()
        },
        RequestAdmissionSession {
            retirement_nonce: "x".repeat(129),
            ..session()
        },
        RequestAdmissionSession {
            deadline_unix_ms: 0,
            ..session()
        },
    ] {
        assert!(!invalid.is_valid());
    }
}

#[test]
fn a_seal_payload_does_not_accept_a_truncated_session() {
    let mut frames = encode_frames(&session());
    // Removing bytes exercises the real decoder rather than inspecting field names.
    let last = frames.pop().unwrap();
    if last.len() > 1 {
        frames.push(last.slice(..last.len() - 1));
    }
    assert!(decode_frames::<RequestAdmissionSession>(&frames).is_err());
}
