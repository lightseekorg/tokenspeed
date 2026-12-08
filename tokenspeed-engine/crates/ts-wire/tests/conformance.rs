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

//! Conformance against messages written by the Python encoder.
//!
//! `tests/fixtures/generate.py` writes each fixture from the real Python
//! structs. Every fixture must decode to exactly the values the generator
//! used (compared as whole structs, so a field read into the wrong slot
//! fails) and re-encode to the same bytes, frame for frame.

use bytes::Bytes;
use ts_wire::{
    control::{
        FlushCacheReqOutput, GetAdmissionReqOutput, GetInternalStateReqOutput,
        GetSharedPrefixPublicationReqInput, GetSharedPrefixPublicationReqOutput,
        PauseSchedulerReqInput, ProfileReq, UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromMooncakeReqInput, PROFILE_START,
    },
    decode_frames, encode_frames,
    handshake::STATUS_HELLO,
    BatchTokenIDOutSlim, ControlOutput, ControlRequest, Dict, EncodeRequest,
    EngineCoreReadyResponse, EngineOutput, EngineRequest, HandshakeAddresses, HandshakeInitMessage,
    Modality, MultimodalDataItem, MultimodalInputs, ReadyMessage, SamplingParams, SessionParams,
    ShmTensorHandle, StrOrList, Tensor, TokenizedGenerateReqInput, Value, Wire,
};

/// A fixture's ZMQ frames: one hex-encoded frame per line.
fn fixture(name: &str) -> Vec<Bytes> {
    let path = format!("{}/tests/fixtures/{name}.hex", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .map(|line| {
            let bytes = (0..line.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&line[i..i + 2], 16).expect("hex"))
                .collect::<Vec<u8>>();
            Bytes::from(bytes)
        })
        .collect()
}

/// Decode an ADD message, check it against `expected`, and check that it
/// re-encodes to the fixture's frames.
fn check_add(name: &str, expected: TokenizedGenerateReqInput) {
    let frames = fixture(name);
    let decoded = EngineRequest::from_frames(&frames).unwrap();
    assert_eq!(decoded, EngineRequest::Add(Box::new(expected)));
    assert_eq!(decoded.to_frames(), frames, "{name} re-encodes differently");
}

/// Decode a single-message fixture, check it, and check the re-encoding.
fn check<T: Wire + std::fmt::Debug + PartialEq>(name: &str, expected: T) {
    let frames = fixture(name);
    assert_eq!(decode_frames::<T>(&frames).unwrap(), expected);
    assert_eq!(
        encode_frames(&expected),
        frames,
        "{name} re-encodes differently"
    );
}

fn s(value: &str) -> String {
    value.to_owned()
}

fn int(value: i64) -> Value {
    Value::from(value)
}

fn tensor(dtype: &str, shape: &[i64], data: Vec<u8>) -> Tensor {
    Tensor {
        dtype: s(dtype),
        shape: shape.to_vec(),
        data: Bytes::from(data),
    }
}

fn le_bytes<const N: usize, T>(
    values: impl IntoIterator<Item = T>,
    to_le: fn(T) -> [u8; N],
) -> Vec<u8> {
    values.into_iter().flat_map(to_le).collect()
}

#[test]
fn generate_minimal() {
    // The Python constructor turns `top_k = -1` into the disabled sentinel;
    // everything else is the unnormalized default.
    let sampling_params = SamplingParams {
        top_k: 1 << 30,
        ..Default::default()
    };
    check_add(
        "generate_minimal",
        TokenizedGenerateReqInput {
            input_ids: Some(vec![1, 2, 3]),
            ..TokenizedGenerateReqInput::new("r-min", sampling_params)
        },
    );
}

#[test]
fn generate_prefill_session() {
    let sampling = SamplingParams {
        top_k: 1 << 30,
        ..Default::default()
    };
    let mut request = TokenizedGenerateReqInput::new("p-session", sampling);
    request.input_ids = Some(vec![1, 2]);
    request.retirement_nonce = Some("nonce:prefill".into());
    request.admission_session = Some(ts_wire::RequestAdmissionSession {
        rid: "p-session".into(),
        request_generation: 73,
        retirement_nonce: "nonce:prefill".into(),
        deadline_unix_ms: 1000,
    });
    check_add("generate_prefill_session", request);
}

#[test]
fn generate_text() {
    let stops = Some(StrOrList::Many(vec![s("</s>"), s("\n\n")]));
    let sampling_params = SamplingParams {
        max_new_tokens: Some(16),
        stop: stops.clone(),
        stop_token_ids: Some(vec![7]),
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
        min_p: 0.05,
        frequency_penalty: 0.1,
        presence_penalty: -0.2,
        repetition_penalty: 1.1,
        min_new_tokens: 2,
        json_schema: Some(s(r#"{"type": "object"}"#)),
        regex: Some(s("[a-z]+")),
        ebnf: Some(s(r#"root ::= "x""#)),
        structural_tag: Some(s(r#"{"tag": 1}"#)),
        ignore_eos: true,
        skip_special_tokens: false,
        spaces_between_special_tokens: false,
        no_stop_trim: true,
        thinking_budget: Some(128),
        custom_params: Some(Dict(vec![
            (
                s("k"),
                Value::Array(vec![int(1), "v".into(), Value::Nil, 2.5.into()]),
            ),
            (s("flag"), true.into()),
        ])),
        stream_interval: Some(4),
        logit_bias: Some(Dict(vec![(s("42"), -1.5)])),
        // resolve_seed derives a missing seed from the rid: crc32("r-text").
        seed: Some(3568737799),
        logprobs: Some(0),
        n: 3,
        stop_strs: stops,
        stop_str_max_len: 4,
        is_normalized: true,
    };
    check_add(
        "generate_text",
        TokenizedGenerateReqInput {
            return_full_vocab_topk: false,
            rid: Some(StrOrList::One(s("r-text"))),
            http_worker_ipc: Some(s("ipc:///tmp/worker")),
            input_text: Some(s("héllo wörld")),
            input_ids: Some(vec![151644, 872, 198, 0, 300000]),
            sampling_params,
            return_logprob: true,
            logprob_start_len: 3,
            top_logprobs_num: 2,
            token_ids_logprob: Some(vec![5, 6]),
            stream: true,
            input_embeds: Some(vec![Value::Array(vec![0.25.into(), (-0.5).into()])]),
            session_params: Some(SessionParams {
                id: Some(s("s1")),
                rid: Some(s("r0")),
                offset: Some(3),
                replace: Some(false),
            }),
            custom_logit_processor: Some(s("processor")),
            return_hidden_states: true,
            created_time: 1.5,
            bootstrap_host: Some(s("10.0.0.1")),
            bootstrap_port: Some(8998),
            bootstrap_room: Some((1 << 40) + 5),
            input_multi_ids: Some(vec![vec![1, 2], vec![3]]),
            input_extra_infos: Some(vec![Dict(vec![
                ("a".into(), int(1)),
                (
                    "b".into(),
                    Value::Array(vec![int(-1), int(-200), int(70000)]),
                ),
            ])]),
            input_ids_unpadded: Some(vec![151644, 872, 198]),
            multimodal_inputs: None,
            validation_error: Some(s("rejected")),
            data_parallel_rank: Some(1),
            cache_session_id: Some(s("cache-session")),
            cache_group_id: Some(s("cache-group")),
            shared_prefix_tokens: vec![1, 3],
            peer_holder: Some(s("10.0.0.2:7100")),
            peer_expected_tokens: Some(128),
            ready_generation: Some(42),
            ready_deadline_unix_ms: Some(1732500000000),
            ready_reply_route: Some(s("decode-result-42")),
            retirement_nonce: None,
            admission_session: None,
        },
    );
}

#[test]
fn generate_multimodal() {
    let item = |modality| MultimodalDataItem {
        modality,
        hash: None,
        pad_value: None,
        offsets: None,
        feature: None,
        feature_shm: None,
        model_specific_data: Dict::default(),
        encoded: None,
        encoded_deepstack: None,
        encode_handshake: None,
    };
    let image = MultimodalDataItem {
        hash: Some(u64::MAX - 2),
        pad_value: Some(151700),
        offsets: Some(vec![(0, 4), (10, 14)]),
        feature: Some(tensor(
            "float32",
            &[2, 4],
            le_bytes((0..8).map(|v| v as f32), f32::to_le_bytes),
        )),
        model_specific_data: Dict(vec![(
            s("image_grid_thw"),
            tensor("int64", &[1, 3], le_bytes([1i64, 2, 2], i64::to_le_bytes)),
        )]),
        encode_handshake: Some(Dict(vec![
            ("bootstrap_room".into(), int(7)),
            ("bootstrap_host".into(), "encoder-0".into()),
            ("bootstrap_port".into(), int(9001)),
        ])),
        ..item(Modality::Image)
    };
    let video = MultimodalDataItem {
        hash: Some(11),
        pad_value: Some(151701),
        offsets: Some(vec![(20, 52)]),
        // bfloat16 1.0 is 0x3f80.
        feature: Some(tensor("bfloat16", &[16, 16], [0x80, 0x3f].repeat(256))),
        encoded: Some(tensor("float16", &[1, 2], vec![0; 4])),
        encoded_deepstack: Some(tensor("float16", &[1, 3], vec![0; 6])),
        ..item(Modality::Video)
    };
    let audio = MultimodalDataItem {
        feature_shm: Some(ShmTensorHandle {
            shm_name: s("/ts_shm_0"),
            shape: vec![3, 4],
            dtype: s("float16"),
        }),
        ..item(Modality::Audio)
    };
    // `temperature=0.0` normalizes to greedy: top_k 1 with the seed pinned.
    let sampling_params = SamplingParams {
        max_new_tokens: Some(8),
        top_k: 1,
        seed: Some(0),
        stop_strs: Some(StrOrList::Many(Vec::new())),
        is_normalized: true,
        ..Default::default()
    };
    let expected = TokenizedGenerateReqInput {
        input_ids: Some((0..60).collect()),
        stream: true,
        multimodal_inputs: Some(MultimodalInputs {
            mm_items: vec![image, video, audio],
            im_token_id: Some(151655),
            video_token_id: Some(151656),
            mrope_positions: Some(tensor(
                "int64",
                &[3, 20],
                le_bytes(0..60i64, i64::to_le_bytes),
            )),
            mrope_position_delta: Some(tensor(
                "int64",
                &[1, 1],
                le_bytes([-3i64], i64::to_le_bytes),
            )),
            mrope_position_delta_scalar: Some(-3),
            mrope_position_delta_repeated_cache: Some(tensor(
                "int32",
                &[1],
                le_bytes([5i32], i32::to_le_bytes),
            )),
        }),
        ..TokenizedGenerateReqInput::new("r-mm", sampling_params)
    };
    check_add("generate_multimodal", expected);

    // The two tensors of at least 256 bytes travel as their own frames.
    let frames = fixture("generate_multimodal");
    let sizes: Vec<_> = frames.iter().map(Bytes::len).collect();
    assert_eq!(sizes[2..], [512, 480]);
}

#[test]
fn encode_request() {
    let expected = EncodeRequest {
        rid: None,
        http_worker_ipc: None,
        request_id: s("e-1"),
        bootstrap_host: s("10.0.0.5"),
        bootstrap_port: 9001,
        bootstrap_room: (1 << 63) + 5,
        items: vec![MultimodalDataItem {
            modality: Modality::Image,
            hash: Some(u64::MAX - 2),
            pad_value: Some(151700),
            offsets: Some(vec![(3, 66), (70, 73)]),
            feature: Some(tensor(
                "float32",
                &[8, 16],
                le_bytes((0..128).map(|v| v as f32), f32::to_le_bytes),
            )),
            feature_shm: None,
            model_specific_data: Dict(vec![(
                s("image_grid_thw"),
                tensor("int64", &[1, 3], le_bytes([1i64, 4, 4], i64::to_le_bytes)),
            )]),
            encoded: None,
            encoded_deepstack: None,
            encode_handshake: None,
        }],
    };
    check("encode_request", expected);
    // The feature travels as its own frame.
    let sizes: Vec<_> = fixture("encode_request").iter().map(Bytes::len).collect();
    assert_eq!(sizes[1..], [512]);
}

#[test]
fn ready_cancel_fences_the_executor_registration() {
    let frames = fixture("ready_cancel");
    let cancel = EngineRequest::ReadyCancel(Box::new(ts_wire::ReadyCancel {
        rid: s("r1"),
        request_generation: 7,
        claim: Some(ts_wire::ReadyClaim {
            rid: s("r1"),
            request_generation: 7,
            landing_id: s("landing"),
            residency_id: 13,
            ready_generation: 17,
            claim_id: s("claim"),
            executor_id: s("executor"),
            reservation_id: 19,
        }),
    }));
    assert_eq!(EngineRequest::from_frames(&frames).unwrap(), cancel);
    assert_eq!(cancel.to_frames(), frames);
}

#[test]
fn ready_migration_identifies_the_observer_and_preserves_the_terminal_outcome() {
    let claim = ts_wire::ReadyClaim {
        rid: s("r1"),
        request_generation: 7,
        landing_id: s("landing"),
        residency_id: 13,
        ready_generation: 17,
        claim_id: s("claim"),
        executor_id: s("executor"),
        reservation_id: 19,
    };
    let mut stage = ts_wire::ReadyMigrationStage {
        stage: s("Failed"),
        version: 6,
        observer_id: s("executor"),
        observed_at_unix_ms: 1_732_500_000_000,
        outcome: Some(s("failed")),
        failure_stage: Some(s("Decode")),
    };
    assert!(stage.is_valid_for(&claim));
    check(
        "ready_migration",
        ts_wire::ReadyNotice {
            kind: s("Migration"),
            claim: claim.clone(),
            reply_route: s("result-route"),
            prefix_end_seq: 1,
            migration: Some(ts_wire::ReadyMigration {
                version: 1,
                stages: vec![stage.clone()],
            }),
            producer_engine_index: Some(3),
            retirement_nonce: None,
        },
    );
    stage.observer_id.clone_from(&claim.landing_id);
    assert!(!stage.is_valid_for(&claim));
}

#[test]
fn abort() {
    let frames = fixture("abort");
    let decoded = EngineRequest::from_frames(&frames).unwrap();
    assert_eq!(decoded, EngineRequest::Abort(vec![s("r1"), s("r2")]));
    assert_eq!(decoded.to_frames(), frames);
}

/// Decode a CONTROL message, check it, and check the re-encoding.
fn check_control(name: &str, expected: ControlRequest) {
    let frames = fixture(name);
    let decoded = EngineRequest::from_frames(&frames).unwrap();
    assert_eq!(decoded, EngineRequest::Control(Box::new(expected)));
    assert_eq!(decoded.to_frames(), frames, "{name} re-encodes differently");
}

/// Decode a control reply as the output socket carries it.
fn check_control_output(name: &str, expected: ControlOutput) {
    let frames = fixture(name);
    let decoded = EngineOutput::from_frames(&frames).unwrap();
    assert_eq!(decoded, EngineOutput::Control(Box::new(expected)));
    assert_eq!(decoded.to_frames(), frames, "{name} re-encodes differently");
}

#[test]
fn control_requests() {
    check_control(
        "control_update_mooncake",
        ControlRequest::UpdateWeightsFromMooncake(UpdateWeightsFromMooncakeReqInput {
            rid: None,
            http_worker_ipc: None,
            version: 7,
            flush_cache: true,
            weight_version: Some(s("7")),
            snapshot: Some(Value::Map(vec![
                ("format_version".into(), int(1)),
                ("version".into(), int(7)),
                (
                    "publishers".into(),
                    Value::Array(vec![Value::Map(vec![("key".into(), "weights/7".into())])]),
                ),
            ])),
        }),
    );
    check_control(
        "control_pause",
        ControlRequest::PauseScheduler(PauseSchedulerReqInput {
            rid: None,
            http_worker_ipc: None,
            mode: s("wait"),
        }),
    );
    check_control(
        "control_profile",
        ControlRequest::Profile(ProfileReq {
            rid: None,
            http_worker_ipc: None,
            kind: PROFILE_START,
            output_dir: Some(s("/traces")),
            start_step: Some(2),
            num_steps: Some(5),
            activities: Some(vec![s("CPU"), s("GPU")]),
            profile_by_stage: true,
            with_stack: Some(false),
            record_shapes: Some(true),
            profile_id: Some(s("p1")),
        }),
    );
    check_control(
        "control_update_distributed",
        ControlRequest::UpdateWeightsFromDistributed(UpdateWeightsFromDistributedReqInput {
            rid: None,
            http_worker_ipc: None,
            names: vec![s("w.a"), s("w.b")],
            dtype_names: vec![s("bfloat16"), s("float32")],
            shapes: vec![vec![2, 3], vec![4]],
            group_name: s("g"),
            flush_cache: false,
            weight_version: None,
        }),
    );
}

#[test]
fn control_outputs() {
    check_control_output(
        "control_output_flush",
        ControlOutput::FlushCache(FlushCacheReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
        }),
    );
    check_control_output(
        "control_output_internal_state",
        ControlOutput::GetInternalState(GetInternalStateReqOutput {
            rid: None,
            http_worker_ipc: None,
            internal_state: Dict(vec![
                (Value::from("max_num_seqs"), int(16)),
                (
                    Value::from("nested"),
                    Value::Map(vec![(
                        Value::from("a"),
                        Value::Array(vec![Value::Float(1.5)]),
                    )]),
                ),
            ]),
        }),
    );
}

#[test]
fn output_slim() {
    let expected = BatchTokenIDOutSlim {
        rids: Some(vec![s("a"), s("b"), s("c")]),
        output_ids: vec![vec![1, 2], vec![], vec![300000]],
        finished_reasons: vec![s(""), s("stop"), s("abort")],
        prompt_tokens: vec![5, 6, 70000],
        completion_tokens: vec![2, 9, 1],
        cached_tokens: vec![0, 4, 65536],
        output_token_logprobs_val: vec![vec![-0.5, -1.25], vec![], vec![-0.0]],
        output_token_logprobs_idx: vec![vec![11, 12], vec![], vec![300001]],
        engine_index: 3,
        num_running: 17,
        num_waiting: 2,
        kv_active_pages: 1000,
        kv_total_pages: 4096,
        kv_used_pages: 1500,
        num_resident_tokens: Some(5_000_000_000),
        num_waiting_uncached_tokens: Some(3_000_000_000),
        ..no_tail()
    };
    let frames = fixture("output_slim");
    assert_eq!(
        EngineOutput::from_frames(&frames).unwrap(),
        EngineOutput::Batch(Box::new(expected.clone()))
    );
    assert_eq!(
        EngineOutput::Batch(Box::new(expected.clone())).to_frames(),
        frames
    );

    let rows: Vec<_> = expected.requests().unwrap().collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(
        (rows[0].rid, rows[0].output_ids, rows[0].finish_reason),
        ("a", &[1, 2][..], None)
    );
    assert_eq!(rows[0].output_token_logprobs, [-0.5, -1.25]);
    assert!(rows[0].output_token_cumulative_probs.is_empty());
    assert_eq!(rows[0].reasoning_tokens, 0);
    assert_eq!(
        (rows[1].finish_reason, rows[1].completion_tokens),
        (Some("stop"), 9)
    );
    assert_eq!(
        (rows[2].finish_reason, rows[2].cached_tokens),
        (Some("abort"), 65536)
    );
}

#[test]
fn output_from_an_older_producer_defaults_the_load_tail() {
    let batch: BatchTokenIDOutSlim = decode_frames(&fixture("output_slim_prefix9")).unwrap();
    assert_eq!(
        batch,
        BatchTokenIDOutSlim {
            rids: Some(vec![s("a")]),
            output_ids: vec![vec![5]],
            finished_reasons: vec![s("length")],
            prompt_tokens: vec![3],
            completion_tokens: vec![1],
            cached_tokens: vec![0],
            output_token_logprobs_val: vec![vec![]],
            output_token_logprobs_idx: vec![vec![]],
            engine_index: 0,
            num_running: 0,
            num_waiting: 0,
            kv_active_pages: 0,
            kv_total_pages: 0,
            ..no_tail()
        }
    );
}

/// A batch whose required columns are empty and whose tail is the default.
fn no_tail() -> BatchTokenIDOutSlim {
    BatchTokenIDOutSlim {
        output_full_vocab_topk: Vec::new(),
        rids: None,
        output_ids: vec![],
        finished_reasons: vec![],
        prompt_tokens: vec![],
        completion_tokens: vec![],
        cached_tokens: vec![],
        output_token_logprobs_val: vec![],
        output_token_logprobs_idx: vec![],
        output_token_cumulative_probs_val: vec![],
        reasoning_tokens: vec![],
        num_resident_tokens: None,
        num_waiting_uncached_tokens: None,
        ready_outputs: Vec::new(),
        ready_load: None,
        request_timing: vec![],
        engine_index: 0,
        num_running: 0,
        num_waiting: 0,
        kv_active_pages: 0,
        kv_total_pages: 0,
        finish_reason_details: vec![],
        kv_used_pages: 0,
        spec_verify_ct: vec![],
        accept_draft_tokens: vec![],
        input_token_logprobs_val: vec![],
        input_token_logprobs_idx: vec![],
        input_top_logprobs_val: vec![],
        input_top_logprobs_idx: vec![],
        output_top_logprobs_val: vec![],
        output_top_logprobs_idx: vec![],
    }
}

#[test]
fn output_slim_tail() {
    let detail = |entries: Vec<(&str, Value)>| {
        Dict(
            entries
                .into_iter()
                .map(|(key, value)| (s(key), value))
                .collect(),
        )
    };
    let expected = BatchTokenIDOutSlim {
        rids: Some(vec![s("a"), s("b")]),
        output_ids: vec![vec![7], vec![8]],
        finished_reasons: vec![s("stop"), s("abort")],
        prompt_tokens: vec![3, 2],
        completion_tokens: vec![1, 1],
        cached_tokens: vec![0, 0],
        output_token_logprobs_val: vec![vec![-0.25], vec![]],
        output_token_logprobs_idx: vec![vec![7], vec![]],
        finish_reason_details: vec![
            Some(detail(vec![
                ("type", Value::from("stop")),
                ("matched", Value::from(7)),
            ])),
            Some(detail(vec![
                ("type", Value::from("abort")),
                ("message", Value::from("Invalid request: too many")),
                ("err_type", Value::from(522)),
                ("status_code", Value::from(400)),
            ])),
        ],
        spec_verify_ct: vec![2, 0],
        accept_draft_tokens: vec![Some(1.5), None],
        input_token_logprobs_val: vec![vec![None, Some(-1.0), Some(-2.5)], vec![]],
        input_token_logprobs_idx: vec![vec![1, 2, 3], vec![]],
        input_top_logprobs_val: vec![
            vec![None, Some(vec![-0.5, -1.0]), Some(vec![-0.75, -2.5])],
            vec![],
        ],
        input_top_logprobs_idx: vec![vec![None, Some(vec![9, 2]), Some(vec![4, 3])], vec![]],
        output_top_logprobs_val: vec![vec![vec![-0.25, -3.0]], vec![]],
        output_top_logprobs_idx: vec![vec![vec![7, 1]], vec![]],
        output_token_cumulative_probs_val: vec![vec![0.75], vec![]],
        reasoning_tokens: vec![1, 0],
        ready_load: Some(ts_wire::output::ReadyLoadReport {
            instance_id: s("D2"),
            report_version: 901,
            observed_at_unix_ms: 1780000000101,
            counts: ts_wire::output::ReadyLoadCounts {
                landing_cleanup: 4,
                import_preparing: 3,
                executor_owned: 2,
                ..Default::default()
            },
        }),
        ready_outputs: vec![
            Some(ts_wire::ReadyOutputIdentity {
                request_generation: 21,
                claim: Some(ts_wire::ReadyClaim {
                    rid: s("a"),
                    request_generation: 21,
                    landing_id: s("D1"),
                    residency_id: 14,
                    ready_generation: 15,
                    claim_id: s("claim"),
                    executor_id: s("D2"),
                    reservation_id: 23,
                }),
            }),
            None,
        ],
        ..no_tail()
    };
    let frames = fixture("output_slim_tail");
    assert_eq!(
        EngineOutput::from_frames(&frames).unwrap(),
        EngineOutput::Batch(Box::new(expected.clone()))
    );
    assert_eq!(
        EngineOutput::Batch(Box::new(expected.clone())).to_frames(),
        frames
    );
    let rows: Vec<_> = expected.requests().unwrap().collect();
    assert_eq!(rows[0].spec_verify_ct, Some(2));
    assert_eq!(rows[0].accept_draft_tokens, Some(1.5));
    assert_eq!(rows[0].output_token_cumulative_probs, [0.75]);
    assert!(rows[1].output_token_cumulative_probs.is_empty());
    assert_eq!(
        rows.iter()
            .map(|row| row.reasoning_tokens)
            .collect::<Vec<_>>(),
        [1, 0]
    );
    assert_eq!(
        rows[0].input_token_logprobs,
        Some((&[None, Some(-1.0), Some(-2.5)][..], &[1, 2, 3][..]))
    );
    assert!(rows[1].input_token_logprobs.is_none() && rows[1].output_top_logprobs.is_none());
    assert_eq!(
        rows[1].finish_details.map(|details| details.0.len()),
        Some(4)
    );
}

#[test]
fn ragged_output_columns_are_rejected() {
    let mut batch: BatchTokenIDOutSlim = decode_frames(&fixture("output_slim")).unwrap();
    batch.cached_tokens.pop();
    let error = batch.requests().err().unwrap();
    assert!(error.to_string().contains("cached_tokens"), "{error}");
}

#[test]
fn cumulative_probabilities_reject_ragged_request_and_token_rows() {
    let mut batch: BatchTokenIDOutSlim = decode_frames(&fixture("output_slim_tail")).unwrap();
    batch.output_token_cumulative_probs_val.pop();
    assert!(batch.requests().is_err());
    batch.output_token_cumulative_probs_val.push(vec![]);
    batch.output_token_cumulative_probs_val[0].push(1.0);
    assert!(batch.requests().is_err());
}

#[test]
fn engine_dead_sentinel() {
    let frames = EngineOutput::Dead.to_frames();
    assert_eq!(frames, [Bytes::from_static(b"ENGINE_CORE_DEAD")]);
    assert_eq!(
        EngineOutput::from_frames(&frames).unwrap(),
        EngineOutput::Dead
    );
}

#[test]
fn handshake_hello() {
    check(
        "handshake_hello",
        ReadyMessage {
            status: Some(s(STATUS_HELLO)),
            local: Some(true),
            headless: Some(false),
            parallel_config_hash: Some(s("abc")),
            engine_count: Some(2),
        },
    );
}

#[test]
fn handshake_init() {
    check(
        "handshake_init",
        HandshakeInitMessage {
            addresses: HandshakeAddresses {
                inputs: vec![s("tcp://127.0.0.1:21000")],
                outputs: vec![s("tcp://127.0.0.1:21001")],
                coordinator_input: Some(s("tcp://127.0.0.1:21003")),
                coordinator_output: Some(s("tcp://127.0.0.1:21004")),
                frontend_stats_publish_address: Some(s("tcp://127.0.0.1:21002")),
            },
            parallel_config: Dict(vec![
                ("data_parallel_size".into(), int(2)),
                (
                    "nested".into(),
                    Value::Map(vec![("x".into(), Value::Array(vec![1.5.into()]))]),
                ),
            ]),
        },
    );
}

#[test]
fn handshake_ready_response() {
    check(
        "handshake_ready_response",
        EngineCoreReadyResponse {
            max_model_len: 32768,
            num_gpu_blocks: 12345,
            prefix_granularity: 64,
            dp_stats_address: Some(s("tcp://127.0.0.1:21005")),
            dtype: s("float16"),
            multimodal_encoder_dtype: Some(s("bfloat16")),
            vllm_version: s("tokenspeed-0.0.0"),
            world_size: 8,
            data_parallel_size: 2,
            tensor_parallel_size: 4,
            pipeline_parallel_size: 3,
            decode_context_parallel_size: 5,
            data_parallel_rank: 1,
            max_num_seqs: 256,
            max_num_batched_tokens: 8192,
            instance_id: s("model-a"),
            kv_cache_size_tokens: Some(790080),
            kv_cache_max_concurrency: Some(24.1),
            kv_events_config: Some(Dict(vec![
                ("publisher".into(), "zmq".into()),
                ("topic".into(), "".into()),
            ])),
            request_types: vec![s("add"), s("abort"), s("control")],
            positional_layouts: Dict(vec![(
                s("ControlReplySlim"),
                vec![s("call_id"), s("success")],
            )]),
            disaggregation_mode: Some(s("prefill")),
            bootstrap_host: Some(s("10.0.0.7")),
            bootstrap_port: Some(8998),
            model_type: Some(s("qwen3_5")),
            architectures: vec![s("Qwen3_5ForConditionalGeneration")],
            mrope_positions: Some(true),
            spatial_merge_size: Some(2),
            image_token_id: Some(248056),
            video_token_id: Some(248057),
            retirement_instance_id: String::new(),
            retirement_version: 0,
            retirement_ranks: Vec::new(),
            output_vocab_size: Some(248000),
        },
    );
}

#[test]
fn admission_cache_group_contract_defaults_for_an_older_engine() {
    let frames = fixture("control_output_admission");
    let expected = GetAdmissionReqOutput {
        rid: None,
        http_worker_ipc: None,
        success: true,
        dp_rank: 2,
        contract_version: 1,
        free_slots: 7,
        total_slots: 8,
        available_blocks: 29,
        total_blocks: 32,
        host_free_blocks: 40,
        host_total_blocks: 64,
        retracted: 3,
        waiting: 4,
        max_tokens: 8192,
        capacity_token_step: 1024,
        capacity_blocks: vec![1, 2, 3, 4],
        cache_group_contract: 1,
        shared_prefix_publication_contract: 1,
        shared_prefix_storage_enabled: true,
    };
    check("control_output_admission", expected.clone());
    let Value::Array(mut fields) = decode_frames::<Value>(&frames).unwrap() else {
        panic!("control messages must be arrays");
    };
    assert_eq!(fields.pop(), Some(Value::from(true)));
    assert_eq!(fields.pop(), Some(Value::from(1_i64)));
    assert_eq!(fields.pop(), Some(Value::from(1_i64)));
    let legacy_frames = encode_frames(&Value::Array(fields));
    let legacy = decode_frames::<GetAdmissionReqOutput>(&legacy_frames).unwrap();
    assert_eq!(
        legacy,
        GetAdmissionReqOutput {
            cache_group_contract: 0,
            shared_prefix_publication_contract: 0,
            shared_prefix_storage_enabled: false,
            ..expected
        }
    );
}

#[test]
fn generate_from_an_older_client_preserves_session_and_tokens() {
    let frames = fixture("generate_text");
    let original = EngineRequest::from_frames(&frames).unwrap();
    let EngineRequest::Add(mut expected) = original else {
        panic!("expected an ADD request");
    };
    let Value::Array(mut fields) = decode_frames::<Value>(&frames[1..]).unwrap() else {
        panic!("generate messages must be arrays");
    };
    // Older clients omitted the optional scoped ordinary Add identity.
    assert_eq!(fields.pop(), Some(Value::Nil));
    expected.admission_session = None;
    // The optional receipt nonce is the new tail; an older client omitted it.
    assert_eq!(fields.pop(), Some(Value::Nil));
    expected.retirement_nonce = None;
    assert_eq!(fields.pop(), Some(Value::from("decode-result-42")));
    assert_eq!(fields.pop(), Some(Value::from(1732500000000_i64)));
    assert_eq!(fields.pop(), Some(Value::from(42_i64)));
    expected.ready_reply_route = None;
    expected.ready_deadline_unix_ms = None;
    expected.ready_generation = None;
    assert_eq!(fields.pop(), Some(Value::from(false)));
    assert_eq!(fields.pop(), Some(Value::from(128)));
    expected.peer_expected_tokens = None;
    assert_eq!(fields.pop(), Some(Value::from("10.0.0.2:7100")));
    expected.peer_holder = None;
    assert_eq!(
        fields.pop(),
        Some(Value::Array(vec![Value::from(1), Value::from(3)]))
    );
    expected.shared_prefix_tokens.clear();
    assert_eq!(fields.pop(), Some(Value::from("cache-group")));
    expected.cache_group_id = None;
    let mut legacy_frames = vec![frames[0].clone()];
    legacy_frames.extend(encode_frames(&Value::Array(fields)));
    assert_eq!(
        EngineRequest::from_frames(&legacy_frames).unwrap(),
        EngineRequest::Add(expected)
    );
}

#[test]
fn shared_prefix_publication_nonce_rank_and_namespace_cross_python_wire() {
    check_control(
        "control_shared_prefix_publication",
        ControlRequest::GetSharedPrefixPublication(GetSharedPrefixPublicationReqInput {
            rid: None,
            http_worker_ipc: None,
            query_id: s("nonce-7"),
            input_ids: vec![1, 2, 3],
            max_prefix_tokens: 2,
        }),
    );
    check_control_output(
        "control_output_shared_prefix_publication",
        ControlOutput::GetSharedPrefixPublication(GetSharedPrefixPublicationReqOutput {
            rid: None,
            http_worker_ipc: None,
            success: true,
            message: String::new(),
            query_id: s("nonce-7"),
            dp_rank: 2,
            status: s("published"),
            confirmed_prefix_tokens: 2,
            storage_namespace: s("deployment-v1"),
            cache_epoch: 7,
        }),
    );
}

#[test]
fn atomic_admission_request_preserves_the_complete_request_payload() {
    let frames = fixture("try_add");
    let EngineRequest::TryAdd(request) = EngineRequest::from_frames(&frames).unwrap() else {
        panic!("TryAdd type")
    };
    let EngineRequest::Add(original) =
        EngineRequest::from_frames(&fixture("generate_minimal")).unwrap()
    else {
        panic!("Add type")
    };
    assert_eq!(request.request, *original);
    assert_eq!(
        request.attempt_nonce,
        "4b6129b3-a674-4fd6-915b-9fa72861f601"
    );
    assert_eq!(EngineRequest::TryAdd(request).to_frames(), frames);
}

#[test]
fn authoritative_admission_reply_round_trips_the_python_wire() {
    let frames = fixture("admission_reply");
    let reply = ts_wire::AdmissionReply {
        rid: s("r-min"),
        engine_index: 1,
        attempt_nonce: s("4b6129b3-a674-4fd6-915b-9fa72861f601"),
        status: s("busy"),
        message: Some(s("landing full")),
        native_admission_id: None,
    };
    check("admission_reply", reply.clone());
    assert_eq!(
        EngineOutput::from_frames(&frames).unwrap(),
        EngineOutput::Admission(reply)
    );
}

#[test]
fn atomic_admission_rejects_legacy_payloads_without_an_attempt_identity() {
    let mut legacy = fixture("generate_minimal");
    legacy[0] = Bytes::from_static(&[ts_wire::frames::REQ_TYPE_TRY_ADD]);
    assert!(EngineRequest::from_frames(&legacy).is_err());

    let request = encode_frames(&Value::Array(vec![
        "TryAddReqInput".into(),
        Value::Nil,
        decode_frames::<Value>(&legacy[1..]).unwrap(),
    ]));
    assert!(decode_frames::<ts_wire::TryAddReqInput>(&request).is_err());
    let old_reply = encode_frames(&Value::Array(vec![
        "AdmissionReply".into(),
        "r-min".into(),
        int(1),
        "busy".into(),
        "landing full".into(),
    ]));
    assert!(EngineOutput::from_frames(&old_reply).is_err());
}

#[test]
fn native_retirement_and_preparation_proofs_match_the_python_wire() {
    let frames = fixture("request_retired");
    let EngineOutput::Retired(receipt) = EngineOutput::from_frames(&frames).unwrap() else {
        panic!("native resource certificate output route");
    };
    assert!(receipt.is_valid());
    assert_eq!(receipt.rid, "retiring");
    assert_eq!(receipt.replica_ranks, [0, 1]);
    assert_eq!(receipt.retired_preparations.len(), 2);
    assert_eq!(EngineOutput::Retired(receipt).to_frames(), frames);
}

#[test]
fn output_without_request_timing_preserves_the_existing_load_tail() {
    let frames = fixture("output_slim");
    let expected: BatchTokenIDOutSlim = decode_frames(&frames).unwrap();
    let Value::Array(mut fields) = decode_frames::<Value>(&frames).unwrap() else {
        panic!("output messages must be arrays");
    };
    // First strip the Ready extension: current main ends at full-vocab top-k.
    assert_eq!(fields.pop(), Some(Value::Nil));
    assert_eq!(fields.pop(), Some(Value::Array(vec![])));
    let current_main: BatchTokenIDOutSlim =
        decode_frames(&encode_frames(&Value::Array(fields.clone()))).unwrap();
    assert_eq!(current_main, expected);
    // Older producers also omit timing and full-vocabulary rows.
    assert_eq!(fields.pop(), Some(Value::Array(vec![])));
    assert_eq!(fields.pop(), Some(Value::Array(vec![])));
    assert_eq!(fields.last(), Some(&Value::from(3_000_000_000_i64)));
    let legacy_frames = encode_frames(&Value::Array(fields));
    let decoded: BatchTokenIDOutSlim = decode_frames(&legacy_frames).unwrap();
    assert_eq!(decoded, expected);
    assert_eq!(decoded.num_resident_tokens, Some(5_000_000_000));
    assert_eq!(decoded.num_waiting_uncached_tokens, Some(3_000_000_000));
    assert!(decoded.request_timing.is_empty());
    assert!(decoded.output_full_vocab_topk.is_empty());
}

#[test]
fn request_timing_tail_roundtrips_and_rejects_ragged_columns() {
    use ts_wire::{RequestClock, RequestTimestamp, RequestTiming, RequestTimingEvents};
    let frames = fixture("output_slim_timing");
    let mut batch: BatchTokenIDOutSlim = decode_frames(&frames).unwrap();
    let timing = RequestTiming {
        role: s("decode"),
        dp_rank: Some(2),
        tp_rank: Some(3),
        clock: RequestClock {
            host_id: s("worker-a"),
            process_instance_id: s("process-a"),
            clock_sync: s("unknown"),
            clock_uncertainty_ns: Some(s("17")),
        },
        events: RequestTimingEvents {
            accepted: Some(RequestTimestamp {
                ts_unix_ns: s("1700000000000000001"),
                ts_mono_ns: Some(s("9007199254740993")),
            }),
            kv_ready: Some(RequestTimestamp {
                ts_unix_ns: s("1700000000200000002"),
                ts_mono_ns: Some(s("9007199454740994")),
            }),
            finished: RequestTimestamp {
                ts_unix_ns: s("1700000000500000003"),
                ts_mono_ns: Some(s("9007199754740995")),
            },
        },
        kv_output_tokens: Some(1),
        e2e_latency_s: Some(0.75),
    };
    assert_eq!(batch.request_timing, [Some(timing.clone()), None]);
    assert_eq!(encode_frames(&batch), frames);
    let rows: Vec<_> = batch.requests().unwrap().collect();
    assert_eq!(rows[0].request_timing, Some(&timing));
    assert_eq!(rows[1].request_timing, None);
    let mut missing = timing;
    missing.events.accepted = None;
    missing.events.kv_ready = None;
    missing.events.finished.ts_mono_ns = None;
    missing.kv_output_tokens = None;
    missing.e2e_latency_s = None;
    let decoded: RequestTiming = decode_frames(&encode_frames(&missing)).unwrap();
    assert_eq!(decoded, missing);
    batch.request_timing.pop();
    assert!(batch
        .requests()
        .err()
        .unwrap()
        .to_string()
        .contains("request_timing"));
}

#[test]
fn request_timing_rejects_malformed_timestamps() {
    let batch: BatchTokenIDOutSlim = decode_frames(&fixture("output_slim_timing")).unwrap();
    let timing = batch.request_timing[0].as_ref().unwrap();
    let Value::Map(mut fields) = decode_frames::<Value>(&encode_frames(timing)).unwrap() else {
        unreachable!()
    };
    let (_, events) = fields
        .iter_mut()
        .find(|(name, _)| *name == Value::from("events"))
        .unwrap();
    *events = Value::Map(vec![(
        Value::from("finished"),
        Value::from("not a timestamp"),
    )]);
    assert!(decode_frames::<ts_wire::RequestTiming>(&encode_frames(&Value::Map(fields))).is_err());
}
