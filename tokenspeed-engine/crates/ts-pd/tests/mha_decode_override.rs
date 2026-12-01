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

//! Effective MHA decode overrides cross the actual bootstrap and transfer
//! compatibility boundaries. Only the cache bytes are fixtures; the HTTP
//! server, parsed contracts, route planner and Ready copy planning are real.

use std::time::Duration;

use serde_json::{Value, json};
use ts_pd::{
    BootstrapServer, Registry,
    layout::{contract::Contract, manifest::build_manifest, route::Planner},
    ready::{ReadyShard, VERSION},
};

mod support;
use support::{FIELDS, layout, tables};

const FIXED: &str = "fa3_mha_decode_with_kvcache_single_split";
const AUTO: &str = "fa3_mha_decode_with_kvcache";

fn wire(base: Option<u64>, selection: Option<Value>) -> String {
    let mut value: Value = serde_json::from_str(&layout(base)).unwrap();
    if let Some(selection) = selection {
        value["mha_decode_kernel_override"] = selection;
    }
    value.to_string()
}

fn contract(selection: Option<Value>) -> Contract {
    Contract::from_wire(wire(None, selection).as_bytes()).unwrap()
}

fn selections() -> Vec<Option<Value>> {
    vec![
        None,
        Some(Value::Null),
        Some(json!(FIXED)),
        Some(json!(AUTO)),
    ]
}

fn compatible(source: &Option<Value>, target: &Option<Value>) -> bool {
    source.as_ref().and_then(Value::as_str) == target.as_ref().and_then(Value::as_str)
}

#[test]
fn invalid_override_values_are_rejected_while_parsing_the_contract() {
    for value in [json!(""), json!(1), json!(false), json!([]), json!({})] {
        let parsed = Contract::from_wire(wire(None, Some(value.clone())).as_bytes());
        assert!(parsed.is_err(), "invalid override was accepted: {value}");
        assert!(
            parsed
                .unwrap_err()
                .to_string()
                .contains("mha_decode_kernel_override")
        );
    }
}

#[test]
fn ordinary_pd_planning_requires_the_same_effective_override() {
    for source in selections() {
        for destination in selections() {
            let source_contract = contract(source.clone());
            let destination_contract = contract(destination.clone());
            let route = Planner::new(1, 1, &source_contract, &destination_contract, None);
            if compatible(&source, &destination) {
                let route = route.unwrap().plan_for_decode_rank(0).unwrap();
                assert_eq!(route.target_prefill_ranks(), vec![0]);
            } else {
                assert!(
                    route.is_err(),
                    "incompatible P/D selections accepted: {source:?} -> {destination:?}"
                );
                assert!(
                    route
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("mha_decode_kernel_override")
                );
            }
        }
    }
}

fn shard(destination: bool, selection: Option<Value>) -> ReadyShard {
    let base = if destination { 0x20000 } else { 0x10000 };
    let layout = wire(Some(base), selection);
    let parsed = Contract::from_wire(layout.as_bytes()).unwrap();
    let manifest = build_manifest(&tables(), &parsed, 0, 0, 48, false).unwrap();
    ReadyShard {
        rid: "mha-override".into(),
        destination,
        claim: None,
        nonce_address: 0,
        signature: [0; 32],
        version: VERSION,
        allocation_id: format!("allocation-{base}"),
        cache_id: format!("cache-{base}"),
        session_id: format!("session-{base}"),
        tp_rank: 0,
        tp_size: 1,
        arena_base: base,
        layout,
        manifest: String::from_utf8(manifest.to_wire().unwrap()).unwrap(),
    }
}

#[test]
fn ready_copy_planning_requires_the_same_effective_override() {
    for source in selections() {
        for destination in selections() {
            let result =
                shard(false, source.clone()).validate_peer(&shard(true, destination.clone()));
            if compatible(&source, &destination) {
                assert_eq!(result.unwrap(), 3 * 2 * 512);
            } else {
                assert!(
                    result.is_err(),
                    "incompatible Ready selections accepted: {source:?} -> {destination:?}"
                );
                assert!(result.unwrap_err().contains("mha_decode_kernel_override"));
            }
        }
    }
}

fn registration(rank: i64, selection: Option<Value>) -> Value {
    json!({
        "role": "Prefill", "world_size": 2, "dp_size": 1, "pp_size": 1,
        "engine_rank": rank, "rank_ip": "127.0.0.1", "rank_port": 7000 + rank,
        "cache_layout": wire(None, selection), "cache_fields_by_stage": [FIELDS],
    })
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(5))
        .build()
}

fn lookup(agent: &ureq::Agent, route: &str) -> Value {
    agent
        .get(&format!("{route}?engine_rank=-1&target_dp_group=-1"))
        .call()
        .unwrap()
        .into_json()
        .unwrap()
}

#[test]
fn bootstrap_refuses_a_different_override_without_replacing_registered_routes() {
    for (first, refused) in [
        (None, Some(json!(FIXED))),
        (Some(json!(FIXED)), None),
        (Some(json!(FIXED)), Some(json!(AUTO))),
    ] {
        let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
        let route = format!("http://127.0.0.1:{}/route", server.port());
        let agent = agent();
        agent
            .put(&route)
            .send_json(registration(0, first.clone()))
            .unwrap();
        let before = lookup(&agent, &route);
        let refused = agent.put(&route).send_json(registration(1, refused));
        assert!(
            refused.is_err(),
            "bootstrap silently mixed effective MHA decode overrides"
        );
        let ureq::Error::Status(status, reply) = refused.unwrap_err() else {
            panic!("expected an explicit HTTP refusal");
        };
        assert_eq!(status, 500);
        assert!(
            reply
                .into_string()
                .unwrap()
                .contains("incompatible layouts")
        );
        assert_eq!(lookup(&agent, &route), before);
        let rank_url = format!("{route}?engine_rank=1&target_dp_group=0");
        assert!(agent.get(&rank_url).call().is_err());
        // The refused rank has published no route and can retry correctly.
        agent.put(&route).send_json(registration(1, first)).unwrap();
        assert!(agent.get(&rank_url).call().is_ok());
    }
}

#[test]
fn bootstrap_accepts_matching_overrides_and_legacy_missing_or_null() {
    for (first, second) in [
        (None, None),
        (None, Some(Value::Null)),
        (Some(json!(FIXED)), Some(json!(FIXED))),
    ] {
        let server = BootstrapServer::start(0, Registry::CacheLayouts).unwrap();
        let route = format!("http://127.0.0.1:{}/route", server.port());
        let agent = agent();
        agent
            .put(&route)
            .send_json(registration(0, first.clone()))
            .unwrap();
        agent
            .put(&route)
            .send_json(registration(1, second))
            .unwrap();
        let info = lookup(&agent, &route);
        let served =
            Contract::from_wire(info["cache_layout"].as_str().unwrap().as_bytes()).unwrap();
        assert_eq!(served, contract(first));
        assert!(
            agent
                .get(&format!("{route}?engine_rank=1&target_dp_group=0"))
                .call()
                .is_ok()
        );
    }
}
