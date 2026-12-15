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

//! Request lifecycle events from registration through the terminal output.

use std::collections::BTreeSet;
use ts_control::{
    ingress::{admit, Admitted, IngressLimits, LogprobServability},
    output::{OutputProcessor, RequestLogConfig, Role},
    request::RequestState,
    request_stats::wall_seconds,
};
use ts_wire::{SamplingParams, TokenizedGenerateReqInput};

fn register(p: &mut OutputProcessor, request: TokenizedGenerateReqInput) {
    let limits = IngressLimits {
        probe_prefill_tokens: 1,
        vocab_size: 128,
        eos_token_ids: vec![2],
        top_k_exclusive_max: None,
        max_model_len: 128,
        max_req_input_len: 120,
        enable_output_logprobs: true,
        requires_bootstrap: false,
        multimodal: false,
        grammar: true,
        reasoning: None,
        reasoning_usage: None,
        logprobs: LogprobServability {
            full_vocab_top_k: 4,
            supports_prompt_logprobs: true,
            logprob_order: "torch".into(),
            blockwise_logprob_order: true,
            pipeline_parallel: false,
            disaggregated: true,
            lm_head_tp_under_dp: false,
            computes_prompt_logprobs: false,
        },
    };
    let Some(Admitted::Run(mut admission)) = admit(request, &limits) else {
        panic!("expected the request to be admitted");
    };
    p.assign_admission(&mut admission.state);
    p.register(admission.rid, admission.state, &admission.sampling_params);
}

#[test]
fn request_events_pair_admission_with_completion_and_transfer_failure() {
    for (attn_tp_rank, include_finish_stats) in [(0, false), (0, true), (1, false), (1, true)] {
        use std::{io::Read, os::unix::net::UnixStream};

        let (writer, mut reader) = UnixStream::pair().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || writer.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let mut p = OutputProcessor::new(
                None,
                4,
                None,
                Role::Decode,
                false,
                RequestLogConfig::for_rank(attn_tp_rank, include_finish_stats),
                false,
                None,
            );
            let params = SamplingParams {
                max_new_tokens: Some(1),
                temperature: 0.75,
                top_p: 0.9,
                top_k: 8,
                min_p: 0.05,
                seed: Some(42),
                frequency_penalty: 0.25,
                presence_penalty: -0.5,
                repetition_penalty: 1.1,
                min_new_tokens: 1,
                ignore_eos: true,
                stream_interval: Some(3),
                thinking_budget: Some(0),
                json_schema: Some("{\n\"type\": \"integer\"\n}".into()),
                ..SamplingParams::default()
            };
            register(
                &mut p,
                TokenizedGenerateReqInput {
                    input_ids: Some(vec![5, 6]),
                    created_time: wall_seconds() - 1.0,
                    stream: true,
                    ..TokenizedGenerateReqInput::new("ok", params)
                },
            );
            p.remote_prefill_done(
                "ok",
                7,
                1,
                None,
                None,
                (std::time::SystemTime::now(), std::time::Instant::now()),
            );
            p.finish_remote_prefill_only("ok");
            let full_vocab = SamplingParams {
                max_new_tokens: Some(3),
                stop_token_ids: Some(vec![9]),
                ..SamplingParams::default()
            };
            register(
                &mut p,
                TokenizedGenerateReqInput {
                    input_ids: Some(vec![8, 9]),
                    return_logprob: true,
                    top_logprobs_num: 4,
                    return_full_vocab_topk: true,
                    ..TokenizedGenerateReqInput::new("failed", full_vocab)
                },
            );
            p.fail_transfer("failed");
            p.fail_transfer("failed");
            let greedy = SamplingParams {
                max_new_tokens: Some(1),
                temperature: 0.0,
                regex: Some("[a-z]+".into()),
                ..SamplingParams::default()
            };
            register(
                &mut p,
                TokenizedGenerateReqInput {
                    input_ids: Some(vec![10, 11]),
                    stream: true,
                    ..TokenizedGenerateReqInput::new("duplicate", greedy)
                },
            );
            let mut refused = RequestState::new(vec![12], 1, BTreeSet::new(), true, None, false);
            refused.abort("duplicate request ID", true, Some(409));
            assert_eq!(
                p.publish_finished_at_admission("duplicate", refused).len(),
                1
            );
            assert!(p.state("duplicate").unwrap().finished_reason.is_none());
            p.remote_prefill_done(
                "duplicate",
                12,
                0,
                None,
                None,
                (std::time::SystemTime::now(), std::time::Instant::now()),
            );
            assert_eq!(
                p.finish_remote_prefill_only("duplicate").released,
                ["duplicate"]
            );
        });
        let mut log = String::new();
        reader.read_to_string(&mut log).unwrap();
        if attn_tp_rank != 0 {
            assert!(log.is_empty(), "{log}");
            continue;
        }
        let lines: Vec<_> = log
            .lines()
            .filter(|line| line.contains("event=ts_request_"))
            .collect();
        assert_eq!(lines.len(), 7, "{log}");
        // Stats belong to the finish event, with no extra log record.
        assert_eq!(log.lines().count(), 7, "{log}");
        let expected: &[&[&str]] = &[
            &[
                "event=ts_request_accepted",
                "rid=\"ok\"",
                "input_tokens=2",
                "max_new_tokens=1",
                "temperature=0.75",
                "top_p=0.9",
                "top_k=8",
                "min_p=0.05",
                "seed=42",
                "frequency_penalty=0.25",
                "presence_penalty=-0.5",
                "repetition_penalty=1.1",
                "min_new_tokens=1",
                "ignore_eos=true",
                "stop_token_ids={}",
                "thinking_budget=0",
                "stream=true",
                "stream_interval=3",
                "return_logprob=false",
                "return_full_vocab_topk=false",
                r#"json_schema="{\n\"type\": \"integer\"\n}""#,
            ],
            &[
                "event=ts_request_finished",
                "rid=\"ok\"",
                "completion_tokens=1",
                "finish_reason=\"length\"",
                "cached_tokens=1",
                "e2e_latency_s=",
            ],
            &[
                "event=ts_request_accepted",
                "rid=\"failed\"",
                "stop_token_ids={2, 9}",
                "stream=false",
                "stream_interval=50",
                "return_logprob=true",
                "logprob_start_len=1",
                "top_logprobs_num=4",
                "return_full_vocab_topk=true",
            ],
            &[
                "event=ts_request_finished",
                "rid=\"failed\"",
                "completion_tokens=0",
                "finish_reason=\"abort\"",
            ],
            &[
                "event=ts_request_accepted",
                "rid=\"duplicate\"",
                "temperature=1.0 ",
                "top_k=1 ",
                "seed=0 ",
                "stream_interval=4",
                r#"regex="[a-z]+""#,
            ],
            &[
                "event=ts_request_finished",
                "rid=\"duplicate\"",
                "finish_reason=\"abort\"",
                "abort_reason=\"duplicate request ID\"",
            ],
            &[
                "event=ts_request_finished",
                "rid=\"duplicate\"",
                "finish_reason=\"length\"",
                "completion_tokens=1",
            ],
        ];
        for (line, fields) in lines.iter().zip(expected) {
            for field in *fields {
                assert!(line.contains(field), "missing {field}: {line}");
            }
        }
        assert!(!lines[3].contains("e2e_latency_s="));
        for field in ["json_schema=", "regex=", "ebnf=", "structural_tag="] {
            assert!(!lines[2].contains(field), "{log}");
        }
        assert_eq!(
            log.matches("RequestStats(").count(),
            if include_finish_stats { 3 } else { 0 }
        );
        for (index, rid) in [(1, "ok"), (3, "failed"), (6, "duplicate")] {
            assert_eq!(
                lines[index].contains("request_stats="),
                include_finish_stats
            );
            if include_finish_stats {
                for field in [
                    format!("Req: {rid} Finish! RequestStats("),
                    "queue_ms=".into(),
                    "ttft_ms=".into(),
                    "total_ms=".into(),
                ] {
                    assert!(lines[index].contains(&field), "{log}");
                }
            }
        }
    }
}
