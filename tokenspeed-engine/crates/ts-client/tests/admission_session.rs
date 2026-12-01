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

//! Real IPC exercise of the authoritative native admission-session exchange.
mod common;
use common::{FakeEngine, Role, ipc_address};
use std::time::Duration;
use ts_client::{AdmissionSessionSeal, ClientConfig, EngineClient, Routing};
use ts_wire::{
    AdmissionSealReply, AdmissionSealRequest, EngineRequest, RequestAdmissionSession,
    RequestNotSubmitted, RetirementResources, SamplingParams, TokenizedGenerateReqInput,
};

fn session(rid: &str) -> RequestAdmissionSession {
    RequestAdmissionSession {
        rid: rid.into(),
        request_generation: 37,
        retirement_nonce: format!("{rid}:decode"),
        deadline_unix_ms: 239000,
    }
}
async fn connect(roles: &[Role], capacity: usize) -> (EngineClient, Vec<FakeEngine>) {
    let address = ipc_address("admission-seal");
    let config = ClientConfig {
        handshake_address: address.clone(),
        input_address: ipc_address("seal-in"),
        output_address: ipc_address("seal-out"),
        first_engine_index: 0,
        num_engines: roles.len() as u16,
        routing: Routing::BootstrapRoom,
        handshake_timeout: Duration::from_secs(5),
        send_timeout: Duration::from_secs(2),
    };
    let waiting = tokio::spawn(EngineClient::connect(config));
    let engines = roles
        .iter()
        .enumerate()
        .map(|(i, role)| common::start_as(&address, i as u16, i as i64, roles.len() as i64, *role))
        .collect();
    let client = waiting.await.unwrap().unwrap();
    client.enable_request_retirement(capacity).unwrap();
    (client, engines)
}
fn reply(request: &AdmissionSealRequest, index: u16, observer: &str) -> AdmissionSealReply {
    AdmissionSealReply {
        seal_id: request.seal_id.clone(),
        session: request.session.clone(),
        producer_engine_index: index,
        not_submitted: Some(RequestNotSubmitted {
            session: request.session.clone(),
            observer_id: observer.into(),
            producer_engine_index: index,
            replica_ranks: vec![u32::from(index)],
            closed_at_unix_ms: 123,
            remaining: RetirementResources::default(),
        }),
        native_admission_id: None,
        error: None,
    }
}

#[tokio::test]
async fn a_seal_waits_for_the_exact_registered_native_proof() {
    let (client, mut engines) = connect(&[Role::SealableRetirementReady("native")], 2).await;
    assert!(client.supports_admission_seal());
    let scope = session("cancelled");
    let result = client.seal_request_admission(0, scope.clone());
    tokio::pin!(result);
    let sent = (tokio::select! { _=&mut result=>panic!("no native proof yet"),message=engines[0].next_received()=>message });
    let EngineRequest::SealAdmission(request) = sent else {
        panic!("a separate seal, never a replay")
    };
    assert_eq!(request.session, scope);
    assert!(
        tokio::time::timeout(Duration::from_millis(10), &mut result)
            .await
            .is_err()
    );
    let expected = reply(&request, 0, "native");
    engines[0].admission_sealed(expected.clone());
    assert_eq!(
        result.await.unwrap(),
        AdmissionSessionSeal::NotSubmitted(expected.not_submitted.unwrap())
    );
}

#[tokio::test]
async fn an_admitted_hint_is_not_an_unallocated_or_retired_certificate() {
    let (client, mut engines) = connect(&[Role::SealableRetirementReady("native")], 2).await;
    let result = client.seal_request_admission(0, session("unknown-ack"));
    tokio::pin!(result);
    let EngineRequest::SealAdmission(request) =
        (tokio::select! { _=&mut result=>panic!("no decision"),m=engines[0].next_received()=>m })
    else {
        panic!("seal")
    };
    let mut answer = reply(&request, 0, "native");
    answer.not_submitted = None;
    answer.native_admission_id = Some(7);
    engines[0].admission_sealed(answer);
    assert_eq!(result.await.unwrap(), AdmissionSessionSeal::Admitted(7));
    assert!(
        tokio::time::timeout(Duration::from_millis(10), client.next_retired_notice())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn a_dropped_seal_waiter_releases_capacity_without_aliasing_a_later_exchange() {
    let (client, mut engines) = connect(&[Role::SealableRetirementReady("native")], 1).await;
    let first = {
        let pending = client.seal_request_admission(0, session("first"));
        tokio::pin!(pending);
        let EngineRequest::SealAdmission(sent) = (tokio::select! { _=&mut pending=>panic!("no decision"),m=engines[0].next_received()=>m })
        else {
            panic!("seal")
        };
        assert!(
            client
                .seal_request_admission(0, session("excess"))
                .await
                .is_err()
        );
        sent
    };
    let pending = client.seal_request_admission(0, session("second"));
    tokio::pin!(pending);
    let EngineRequest::SealAdmission(sent) =
        (tokio::select! { _=&mut pending=>panic!("no decision"),m=engines[0].next_received()=>m })
    else {
        panic!("seal")
    };
    assert_ne!(first.seal_id, sent.seal_id);
    engines[0].admission_sealed(reply(&first, 0, "native"));
    assert!(
        tokio::time::timeout(Duration::from_millis(10), &mut pending)
            .await
            .is_err()
    );
    let answer = reply(&sent, 0, "native");
    engines[0].admission_sealed(answer.clone());
    assert_eq!(
        pending.await.unwrap(),
        AdmissionSessionSeal::NotSubmitted(answer.not_submitted.unwrap())
    );
}

#[tokio::test]
async fn old_capabilities_fail_before_sending_or_replaying_a_request() {
    let (client, mut engines) = connect(&[Role::RetirementReady("old")], 1).await;
    assert!(!client.supports_admission_seal());
    assert!(
        client
            .seal_request_admission(0, session("old"))
            .await
            .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(10), engines[0].received.recv())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn wrong_identity_or_replica_scope_never_completes_a_seal() {
    for wrong in [
        "nonce",
        "generation",
        "engine",
        "observer",
        "ranks",
        "resources",
    ] {
        let (client, mut engines) = connect(&[Role::SealableRetirementReady("native")], 1).await;
        let pending = client.seal_request_admission(0, session(wrong));
        tokio::pin!(pending);
        let EngineRequest::SealAdmission(sent) = (tokio::select! { _=&mut pending=>panic!("no decision"),m=engines[0].next_received()=>m })
        else {
            panic!("seal")
        };
        let mut answer = reply(&sent, 0, "native");
        let proof = answer.not_submitted.as_mut().unwrap();
        match wrong {
            "nonce" => {
                answer.session.retirement_nonce = "different".into();
                proof.session = answer.session.clone();
            }
            "generation" => {
                answer.session.request_generation += 1;
                proof.session = answer.session.clone();
            }
            "engine" => {
                answer.producer_engine_index = 1;
                proof.producer_engine_index = 1;
            }
            "observer" => proof.observer_id = "old-incarnation".into(),
            "ranks" => proof.replica_ranks = vec![0, 1],
            "resources" => proof.remaining.writes = 1,
            _ => unreachable!(),
        }
        engines[0].admission_sealed(answer);
        assert!(
            tokio::time::timeout(Duration::from_secs(1), pending)
                .await
                .unwrap()
                .is_err(),
            "{wrong}"
        );
    }
}

#[tokio::test]
async fn a_seal_uses_the_selected_dp_and_never_broadcasts_to_other_engines() {
    let (client, mut engines) = connect(
        &[
            Role::SealableRetirementReady("native0"),
            Role::SealableRetirementReady("native1"),
        ],
        2,
    )
    .await;
    let mut request = TokenizedGenerateReqInput::new("dp", SamplingParams::default());
    request.bootstrap_room = Some(0);
    request.data_parallel_rank = Some(1);
    assert_eq!(client.request_engine_index(&request).unwrap(), 1);
    let pending = client.seal_request_admission(1, session("dp"));
    tokio::pin!(pending);
    let EngineRequest::SealAdmission(sent) =
        (tokio::select! { _=&mut pending=>panic!("no decision"),m=engines[1].next_received()=>m })
    else {
        panic!("seal")
    };
    assert!(
        tokio::time::timeout(Duration::from_millis(10), engines[0].received.recv())
            .await
            .is_err()
    );
    engines[1].admission_sealed(reply(&sent, 1, "native1"));
    assert!(matches!(
        pending.await.unwrap(),
        AdmissionSessionSeal::NotSubmitted(_)
    ));
}
