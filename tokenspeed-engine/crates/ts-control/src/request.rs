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

//! A request's generation state.

use std::collections::BTreeSet;

use ts_wire::{
    codec::Dict,
    output::{FinishDetails, PromptTopLogprobs, TopLogprobRows, TopLogprobs},
    value::Value,
};

use crate::grammar::ReasoningGrammar;

/// Why an abort happened, as the frontend sees it (`ABORT_CODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortCode {
    /// A PD or EPD transfer failed.
    TransferFailed = 521,
    /// Any other cause.
    UnknownError = 522,
    /// The NaN guard caught corrupted numbers.
    NumericalError = 523,
    /// A capacity retraction could not image its victim; resubmitting
    /// succeeds.
    CapacityAbort = 524,
}

/// Why a request ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// It generated its token budget.
    Length(i64),
    /// It sampled one of its stop tokens.
    MatchedToken(i32),
    /// It was aborted, by the client or the engine.
    Abort {
        /// What the frontend reports.
        message: String,
        /// The kind of abort.
        err_type: AbortCode,
        /// The HTTP status the frontend answers with (400 for a client
        /// error), or `None` for an internal error.
        status_code: Option<u16>,
    },
}

impl FinishReason {
    /// An abort of no particular kind.
    pub fn abort(message: impl Into<String>) -> Self {
        FinishReason::Abort {
            message: message.into(),
            err_type: AbortCode::UnknownError,
            status_code: None,
        }
    }

    /// The finish type the output wire carries.
    pub fn wire_type(&self) -> &'static str {
        match self {
            FinishReason::Length(_) => "length",
            FinishReason::MatchedToken(_) => "stop",
            FinishReason::Abort { .. } => "abort",
        }
    }

    /// The abort's message, if this is one.
    pub fn abort_message(&self) -> Option<&str> {
        match self {
            FinishReason::Abort { message, .. } => Some(message),
            _ => None,
        }
    }

    /// The reason in full (`BaseFinishReason.to_json()`), keys in its order.
    pub fn details(&self) -> FinishDetails {
        let entry = |key: &str, value: Value| (key.to_owned(), value);
        let text = |value: &str| Value::Str(value.to_owned());
        Dict(match self {
            FinishReason::Length(length) => vec![
                entry("type", text("length")),
                entry("length", Value::from(*length)),
            ],
            FinishReason::MatchedToken(token) => vec![
                entry("type", text("stop")),
                entry("matched", Value::from(i64::from(*token))),
            ],
            FinishReason::Abort {
                message,
                err_type,
                status_code,
            } => {
                let mut entries = vec![
                    entry("type", text("abort")),
                    entry("message", text(message)),
                    entry("err_type", Value::from(*err_type as i64)),
                ];
                if let Some(code) = status_code {
                    entries.push(entry("status_code", Value::from(i64::from(*code))));
                }
                entries
            }
        })
    }
}

/// One position's top-k alternatives: their logprobs and token ids.
type Alternatives = (Vec<f64>, Vec<i32>);

/// A request's prompt logprobs once its prompt completed, as the frontend
/// receives them.
#[derive(Debug, Clone, PartialEq)]
pub struct InputLogprobs {
    /// `None` for the first position, then each position's logprob given
    /// its prefix.
    pub values: Vec<Option<f64>>,
    /// The prompt tokens from the start position on.
    pub ids: Vec<i32>,
    /// The top-k alternatives at each position (`None` for the first), when
    /// the request asked for them.
    pub top: Option<PromptTopLogprobs>,
    /// The logprobs of the request's own token ids at each position, in
    /// each list's order (`None` for the first position and for an empty
    /// list), when the request asked for them.
    pub token_ids: Option<Vec<Option<Vec<f64>>>>,
}

/// What a request returns beyond each sampled token's logprob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogprobRequest {
    /// The first prompt position whose logprob it returns; -1 for the last
    /// one, which needs no logits.
    pub start: i64,
    /// Top-k alternatives per position, 0 for none.
    pub top_logprobs_num: usize,
    /// This engine runs the prompt rows (not the PD decode role, whose
    /// prefill node returns the prompt logprobs).
    pub computes_prompt_logprobs: bool,
}

/// What the device needs to cut a request's verify rounds (`StopCriteria`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopCriteria {
    /// Tokens that end the request, sorted; empty under `ignore_eos`.
    pub stop_token_ids: Vec<i32>,
    /// Prompt length plus the token budget.
    pub token_limit: i64,
}

/// Cache ownership IDs have the same UTF-8 byte limit at ingress and demotion.
pub(crate) const MAX_CACHE_SESSION_ID_BYTES: usize = 4096;

/// The device's per-request stop table width (`MAX_STOP_TOKEN_IDS`).
pub const MAX_STOP_TOKEN_IDS: usize = 16;

/// A request's cumulative reasoning-token usage, counted by token id before
/// detokenization. Delimiters belong to neither the reasoning nor the answer.
#[derive(Debug, Clone)]
pub struct ReasoningTokens {
    open_id: i32,
    close_id: i32,
    /// Ends the block without the closer; empty when there is none.
    implicit_closer: Vec<i32>,
    in_reasoning: bool,
    count: i64,
    /// The last `implicit_closer.len()` tokens seen inside the block.
    recent: Vec<i32>,
}

impl ReasoningTokens {
    /// Start a counter from the request's rendered prompt.
    pub fn new(grammar: &ReasoningGrammar, prompt_ids: &[i32]) -> Self {
        let (open_id, close_id) = grammar.markers.unwrap_or((-1, -1));
        let in_reasoning = open_id >= 0
            && crate::grammar::prompt_ends_inside_block(
                prompt_ids,
                open_id,
                close_id,
                &grammar.implicit_closer,
            );
        // Templates without known single-token markers cannot account by
        // token id; leave them at zero rather than counting the whole reply.
        Self {
            open_id,
            close_id,
            implicit_closer: grammar.implicit_closer.clone(),
            in_reasoning,
            count: 0,
            recent: Vec::new(),
        }
    }

    /// Add committed output tokens. Retraction keeps these tokens and only
    /// rebuilds their KV prefix, so each one is counted exactly once.
    pub fn push(&mut self, token_ids: impl IntoIterator<Item = i32>) {
        for id in token_ids {
            if id == self.open_id {
                self.in_reasoning = true;
                self.recent.clear();
            } else if id == self.close_id {
                self.in_reasoning = false;
            } else if self.in_reasoning {
                self.count += 1;
                self.recent.push(id);
                let k = self.implicit_closer.len();
                if k > 0 && self.recent.ends_with(&self.implicit_closer) {
                    // The opener's own tokens were counted as they came; they
                    // belong to the tool block, not to the reasoning.
                    self.count -= k as i64;
                    self.in_reasoning = false;
                    self.recent.clear();
                }
            }
        }
    }

    /// Tokens inside the reasoning block so far.
    pub fn count(&self) -> i64 {
        self.count
    }
}

/// Remote interval confirmed for this request and its first committed use.
#[derive(Clone, Debug, Default)]
pub struct PeerUsage {
    /// Prediction absent for older clients.
    pub expected: Option<u64>,
    /// Landing interval beyond the reader's local prefix.
    pub window: Option<(i32, i32)>,
    /// First successful prefill commit resolves this exactly once.
    pub actual: Option<u64>,
    /// Last authoritative peer lifecycle result observed by this request.
    pub disposition: &'static str,
    /// Scheduler choice at local admission, when observed.
    pub local_reason: Option<String>,
    /// Time of the first lookup dispatch.
    pub lookup_at: Option<std::time::Instant>,
    /// Time at which a successful lookup advanced to admission.
    pub admission_at: Option<std::time::Instant>,
}

impl PeerUsage {
    /// The plan and async Host paths both finish admission at dispatch.
    pub(crate) fn begin_landing(
        &mut self,
        now: std::time::Instant,
        metrics: &ts_metrics::PeerMetrics,
    ) {
        if let Some(start) = self.admission_at.take() {
            metrics.stage("admission", "ok", now.duration_since(start).as_secs_f64());
        }
        self.disposition = "landing";
    }
}

/// Actual nonempty output blocks on this engine, independent of forward timing.
/// Present only after a metrics-enabled request emits its first token block.
#[derive(Debug, Clone)]
pub(crate) struct StreamOutputTiming {
    pub first_output: f64,
    pub last_output: f64,
    pub first_chunk_tokens: usize,
    pub output_tokens: usize,
}

impl StreamOutputTiming {
    pub fn e2e_tpot(&self, finished: f64) -> Option<f64> {
        let subsequent = self.output_tokens - self.first_chunk_tokens;
        (subsequent > 0).then(|| (finished - self.first_output).max(0.0) / subsequent as f64)
    }
}

/// One admitted request.
#[derive(Debug, Clone)]
pub struct RequestState {
    /// Present on requests dispatched with a peer hint.
    pub peer_usage: Option<PeerUsage>,
    /// Prompt token ids.
    pub prompt_ids: Vec<i32>,
    /// Prompt length.
    pub prompt_len: i64,
    /// The token budget, already clamped to the context.
    pub max_new_tokens: i64,
    /// Tokens that end the request: its own stop ids and the model's EOS
    /// ids; none under `ignore_eos`.
    pub stop_token_ids: BTreeSet<i32>,
    /// Stream every step rather than every [`FORCED_STREAM_INTERVAL`].
    pub stream: bool,
    /// The request's own streaming interval, if it set one.
    pub stream_interval: Option<i64>,
    /// Return each sampled token's logprob.
    pub return_logprob: bool,
    /// The first prompt position whose logprob it returns, resolved.
    pub logprob_start_len: i64,
    /// Top-k alternatives it returns per position, 0 for none.
    pub top_logprobs_num: usize,
    /// It returns prompt logprobs (logprobs on, on a role that computes the
    /// prompt).
    pub returns_input_logprobs: bool,

    /// Prompt tokens computed so far.
    pub computed_length: i64,
    /// Generated tokens.
    pub output_ids: Vec<i32>,
    /// Cumulative reasoning usage; `None` without a reasoning parser.
    pub reasoning_tokens: Option<ReasoningTokens>,
    /// Their logprobs, when requested.
    pub output_logprobs: Vec<f64>,
    /// Selected tokens' cumulative probability mass, when diagnostics and
    /// logprobs are enabled.
    pub output_token_cumulative_probs: Vec<f64>,
    /// Their top-k alternatives' logprobs and ids, when requested.
    pub output_top_logprobs: Option<TopLogprobs>,
    /// Unsent binary full-vocabulary rows, moved into each streamed output.
    pub output_full_vocab_topk: Vec<u8>,
    /// Zero for ordinary requests; otherwise the launch-time head width.
    pub full_vocab_top_k: usize,
    /// Vocabulary bound used when validating the binary rows.
    pub full_vocab_topk_vocab_size: i64,
    /// The prompt positions' logprobs as the chunks deliver them, over
    /// `[logprob_start_len, prompt_len - 1)`; `None` when none is wanted.
    pub input_logprob_rows: Option<Vec<Option<f64>>>,
    /// Their top-k alternatives, when requested.
    pub input_top_logprob_rows: Option<Vec<Option<Alternatives>>>,
    /// The token ids it asks prompt logprobs for (`token_ids_logprob_rows`):
    /// one list per position of `[logprob_start_len, prompt_len - 1)`; an
    /// empty list skips its position.
    pub token_ids_logprob_rows: Option<Vec<Vec<i32>>>,
    /// Their logprobs as the chunks deliver them; `None` where none arrived
    /// yet or the list is empty.
    pub input_token_ids_logprob_rows: Option<Vec<Option<Vec<f64>>>>,
    /// The completed prompt logprobs, until the first output takes them.
    pub input_logprobs: Option<InputLogprobs>,
    /// They were sent.
    pub input_logprobs_sent: bool,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: i64,
    /// The continual-prompting session the request belongs to, when it
    /// names one; traces group a session's requests under it.
    pub session_id: Option<String>,
    /// Speculative verify rounds this request took part in.
    pub spec_verify_ct: i64,
    /// The decode reservation last sent to the scheduler
    /// (`UpdateReserveNumTokens`), which keeps it until it is sent another.
    pub decode_reserve: Option<i32>,
    /// Once it finished with speculative decoding, its accepted tokens per
    /// verify round.
    pub accept_draft_tokens: Option<f64>,
    /// A NaN flag on a prefill chunk that owed no token: the request aborts
    /// once its prompt completes.
    pub numerical_error_detected: bool,
    /// Set once the request ended.
    pub finished_reason: Option<FinishReason>,
    /// The client aborted it (or a pause did).
    pub to_abort: bool,
    /// An aborted request whose client still waits for a final output
    /// (pause-initiated aborts).
    pub abort_notify_client: bool,

    /// When it reached the scheduler's waiting queue, until its first
    /// forward observes the wait.
    pub submitted_at: Option<std::time::Instant>,
    /// Decode KV landing, until its first decode dispatch observes the wait.
    pub decode_ready_at: Option<std::time::Instant>,
    /// When the frontend received it (wall-clock seconds), 0 if it did not
    /// say.
    pub created_time: f64,
    /// Request modality retained after encoder inputs are consumed.
    pub metric_media: Option<ts_metrics::RequestMedia>,
    /// When this role's first output token existed (wall-clock seconds), 0
    /// until then. On a decode role this is normally the first local decode
    /// output; a remote prefill's bootstrap token alone does not stamp it,
    /// except when that token ends the request. Unlike `timings`, this is
    /// collected whenever the rank reports engine metrics.
    pub first_token_time: f64,
    pub(crate) stream_output_timing: Option<StreamOutputTiming>,
    /// Its lifecycle timestamps, with `--enable-log-request-stats`.
    pub timings: Option<crate::request_stats::RequestTimings>,
    /// Boundaries returned once on the final response; independent of logging.
    pub(crate) request_timing: crate::request_timing::RequestTimingState,
    /// First PD lifecycle timestamps, retained until request release on every PD rank.
    pub(crate) pd_timings: Option<Box<crate::request_stats::PdTimings>>,
    /// One-shot pure prefill execution timing: stamped on first prefill
    /// dispatch, recorded once on final prompt chunk commit, and never
    /// re-armed on later decode or retraction-replay batches.
    pub(crate) prefill_execution: PrefillExecutionTiming,
    /// The matcher of its grammar, once compiled.
    pub grammar: Option<RequestGrammar>,

    /// Which admission this is: unique per processor, so a client reusing a
    /// finished request's id is a different request.
    pub admission: u64,
    /// Generated tokens already sent.
    pub send_token_offset: usize,
    /// The final output was sent.
    pub finished_output: bool,
}

/// One-shot timing state for a request's pure prefill execution latency.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum PrefillExecutionTiming {
    #[default]
    Pending,
    Started(std::time::Instant),
    Recorded,
}

/// A request's grammar matcher, shared with the data plane by `handle`.
#[derive(Clone)]
pub struct RequestGrammar {
    /// The data plane's handle on it.
    pub handle: u64,
    /// The matcher.
    pub matcher: ts_grammar::table::SharedMatcher,
}

impl std::fmt::Debug for RequestGrammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestGrammar")
            .field("handle", &self.handle)
            .finish_non_exhaustive()
    }
}

/// Non-streaming requests are still flushed every this many tokens.
pub const FORCED_STREAM_INTERVAL: i64 = 50;

impl RequestState {
    /// A request with nothing generated yet.
    pub fn new(
        prompt_ids: Vec<i32>,
        max_new_tokens: i64,
        stop_token_ids: BTreeSet<i32>,
        stream: bool,
        stream_interval: Option<i64>,
        return_logprob: bool,
    ) -> Self {
        let prompt_len = prompt_ids.len() as i64;
        Self {
            prompt_len,
            prompt_ids,
            max_new_tokens,
            stop_token_ids,
            stream,
            stream_interval,
            return_logprob,
            logprob_start_len: (prompt_len - 1).max(0),
            top_logprobs_num: 0,
            returns_input_logprobs: false,
            computed_length: 0,
            output_ids: Vec::new(),
            reasoning_tokens: None,
            output_logprobs: Vec::new(),
            output_token_cumulative_probs: Vec::new(),
            output_top_logprobs: None,
            output_full_vocab_topk: Vec::new(),
            full_vocab_top_k: 0,
            full_vocab_topk_vocab_size: 0,
            input_logprob_rows: None,
            input_top_logprob_rows: None,
            token_ids_logprob_rows: None,
            input_token_ids_logprob_rows: None,
            input_logprobs: None,
            input_logprobs_sent: false,
            cached_tokens: 0,
            peer_usage: None,
            session_id: None,
            spec_verify_ct: 0,
            decode_reserve: None,
            accept_draft_tokens: None,
            numerical_error_detected: false,
            finished_reason: None,
            to_abort: false,
            abort_notify_client: false,
            submitted_at: None,
            decode_ready_at: None,
            created_time: 0.0,
            metric_media: None,
            first_token_time: 0.0,
            stream_output_timing: None,
            timings: None,
            request_timing: crate::request_timing::RequestTimingState::default(),
            pd_timings: None,
            prefill_execution: PrefillExecutionTiming::Pending,
            grammar: None,
            admission: 0,
            send_token_offset: 0,
            finished_output: false,
        }
    }

    /// Set what the request returns beyond each sampled token's logprob
    /// (`return_logprob` already on).
    pub fn set_logprobs(&mut self, request: LogprobRequest) {
        let last_position = (self.prompt_len - 1).max(0);
        // -1, the default, is the last position.
        self.logprob_start_len = if request.start < 0 {
            last_position
        } else {
            request.start.min(last_position)
        };
        self.top_logprobs_num = request.top_logprobs_num;
        self.returns_input_logprobs = self.return_logprob && request.computes_prompt_logprobs;
        let scored = (last_position - self.logprob_start_len) as usize;
        if self.wants_input_logprobs() {
            // Finalization prepends the unscored first position. Reserve its
            // slot now so the completed output can reuse this allocation.
            let mut rows = Vec::with_capacity(scored + 1);
            rows.resize(scored, None);
            self.input_logprob_rows = Some(rows);
            if self.top_logprobs_num > 0 {
                self.input_top_logprob_rows = Some(vec![None; scored]);
            }
        }
        // Also for a start at the last position, whose reply is one `None`.
        if self.token_ids_logprob_rows.is_some() {
            self.input_token_ids_logprob_rows = Some(vec![None; scored]);
        }
        if self.return_logprob && self.top_logprobs_num > 0 {
            self.output_top_logprobs = Some((Vec::new(), Vec::new()));
        }
    }

    /// Whether some prompt position needs logits for its logprob: the
    /// default start, the last prompt position, needs none.
    pub fn wants_input_logprobs(&self) -> bool {
        self.returns_input_logprobs && self.logprob_start_len < self.prompt_len - 1
    }

    /// Finalization remains complete after the output takes ownership of
    /// the buffers, including when a retraction replays the prompt.
    pub fn input_logprobs_finalized(&self) -> bool {
        self.input_logprobs.is_some() || self.input_logprobs_sent
    }

    /// Store one chunk's prompt logprobs for positions `[start, start + n)`,
    /// their top-k alternatives (most likely first), cut to the request's
    /// own count, and the logprobs of the request's own token ids (each
    /// position's count, then the values flat in position order).
    pub fn record_input_logprobs(
        &mut self,
        start: i64,
        logprobs: &[f64],
        top: Option<TopLogprobRows<'_>>,
        token_ids: Option<(&[i64], &[f64])>,
    ) -> Result<(), String> {
        let rows = self
            .input_logprob_rows
            .as_mut()
            .ok_or("prompt logprobs recorded for a request that wants none")?;
        let offset = start - self.logprob_start_len;
        if offset < 0 || offset as usize + logprobs.len() > rows.len() {
            return Err(format!(
                "prompt logprob rows [{start}, {}) fall outside [{}, {})",
                start + logprobs.len() as i64,
                self.logprob_start_len,
                self.prompt_len - 1
            ));
        }
        let offset = offset as usize;
        for (row, logprob) in rows[offset..].iter_mut().zip(logprobs) {
            *row = Some(*logprob);
        }
        if let Some(top_rows) = self.input_top_logprob_rows.as_mut() {
            let (values, ids) = top.ok_or(
                "prompt logprobs recorded without the top-k alternatives the request asked for",
            )?;
            let k = self.top_logprobs_num;
            for (row, (row_values, row_ids)) in
                top_rows[offset..].iter_mut().zip(values.iter().zip(ids))
            {
                *row = Some((
                    row_values[..k.min(row_values.len())].to_vec(),
                    row_ids[..k.min(row_ids.len())].to_vec(),
                ));
            }
        }
        if let Some(id_rows) = self.input_token_ids_logprob_rows.as_mut() {
            let (counts, values) = token_ids.ok_or(
                "prompt logprobs recorded without the token id logprobs the request asked for",
            )?;
            let mut values = values.iter().copied();
            for (row, &count) in id_rows[offset..].iter_mut().zip(counts) {
                // A skipped position stays `None`; a re-prefill overwrites.
                *row = (count > 0).then(|| values.by_ref().take(count as usize).collect());
            }
        }
        Ok(())
    }

    /// Assemble the prompt logprobs once the prompt's final chunk
    /// committed; a second call keeps them.
    pub fn finalize_input_logprobs(&mut self) -> Result<(), String> {
        if !self.returns_input_logprobs || self.input_logprobs_finalized() {
            return Ok(());
        }
        let mut rows = self.input_logprob_rows.take().unwrap_or_default();
        let missing = rows.iter().filter(|row| row.is_none()).count();
        if missing > 0 {
            // Every scored position is recomputed by a chunk that commits
            // before the prompt completes, so a gap is a planning bug.
            return Err(format!(
                "prompt logprobs incomplete: {missing} of {} positions have no value",
                rows.len()
            ));
        }
        let start = self.logprob_start_len as usize;
        rows.insert(0, None);
        let values = rows;
        let ids = self.prompt_ids[start..].to_vec();
        if values.len() != ids.len() {
            return Err(format!(
                "prompt logprobs have {} values for {} tokens",
                values.len(),
                ids.len()
            ));
        }
        let top = if self.top_logprobs_num > 0 {
            let tops = self.input_top_logprob_rows.take().unwrap_or_default();
            if tops.len() != values.len() - 1 || tops.iter().any(Option::is_none) {
                return Err(format!(
                    "prompt top-k logprobs incomplete: {} of {} positions have alternatives",
                    tops.iter().filter(|top| top.is_some()).count(),
                    values.len() - 1
                ));
            }
            // The first position has no alternatives, like its value.
            let (top_values, top_ids): (Vec<_>, Vec<_>) = tops.into_iter().flatten().unzip();
            Some((
                std::iter::once(None)
                    .chain(top_values.into_iter().map(Some))
                    .collect(),
                std::iter::once(None)
                    .chain(top_ids.into_iter().map(Some))
                    .collect(),
            ))
        } else {
            None
        };
        let token_ids = match (
            self.token_ids_logprob_rows.take(),
            self.input_token_ids_logprob_rows.take(),
        ) {
            (None, None) => None,
            (Some(asked), Some(rows)) => {
                // Lengths first: `zip` alone would hide a short side.
                let complete = asked.len() == rows.len()
                    && rows.len() == values.len() - 1
                    && asked
                        .iter()
                        .zip(&rows)
                        .all(|(ids, row)| row.as_ref().map_or(0, Vec::len) == ids.len());
                if !complete {
                    return Err(format!(
                        "prompt token id logprobs incomplete for {} positions",
                        values.len() - 1
                    ));
                }
                // The first position has none, like its value.
                Some(std::iter::once(None).chain(rows).collect())
            }
            // One half without the other is a planning bug, never a reply
            // without the token id logprobs.
            _ => return Err("prompt token id logprobs lost their request state".to_owned()),
        };
        self.input_logprobs = Some(InputLogprobs {
            values,
            ids,
            top,
            token_ids,
        });
        Ok(())
    }

    /// Whether the request ended.
    pub fn finished(&self) -> bool {
        self.finished_reason.is_some()
    }

    /// Whether the whole prompt is computed.
    pub fn prefill_finished(&self) -> bool {
        self.computed_length >= self.prompt_len
    }

    /// Where the device cuts this request's verify rounds.
    pub fn stop_criteria(&self) -> StopCriteria {
        StopCriteria {
            stop_token_ids: self.stop_token_ids.iter().copied().collect(),
            token_limit: self.prompt_len + self.max_new_tokens,
        }
    }

    /// Abort the request; `notify_client` keeps streaming its final output.
    /// End the request with an abort; `status_code` is the HTTP status the
    /// frontend answers with (400 for the request's own error), or `None`.
    pub fn abort(&mut self, message: &str, notify_client: bool, status_code: Option<u16>) {
        self.to_abort = true;
        self.abort_notify_client = notify_client;
        self.finished_reason = Some(FinishReason::Abort {
            message: message.to_owned(),
            err_type: AbortCode::UnknownError,
            status_code,
        });
    }

    /// End the request if its last token ended it.
    pub fn check_finished(&mut self, skip_grammar_termination: bool) {
        if self.finished() {
            return;
        }
        // A grammar's end comes first. Where the data plane advances the
        // matcher, the commit names the terminating token itself, so the
        // check would fire again on every later token.
        if !skip_grammar_termination {
            if let (Some(grammar), Some(&last)) = (&self.grammar, self.output_ids.last()) {
                if grammar
                    .matcher
                    .lock()
                    .expect("matcher lock")
                    .is_terminated()
                {
                    self.finished_reason = Some(FinishReason::MatchedToken(last));
                    return;
                }
            }
        }
        if self.output_ids.len() as i64 >= self.max_new_tokens {
            self.finished_reason = Some(FinishReason::Length(self.max_new_tokens));
            return;
        }
        if let Some(&last) = self.output_ids.last() {
            if self.stop_token_ids.contains(&last) {
                self.finished_reason = Some(FinishReason::MatchedToken(last));
            }
        }
    }

    /// The token interval for a streaming request, including the server default.
    pub(crate) fn streaming_interval(&self, default_stream_interval: i64) -> Option<i64> {
        self.stream.then(|| {
            self.stream_interval
                .unwrap_or(default_stream_interval)
                .max(1)
        })
    }

    /// Whether this step's output is due to the frontend.
    pub fn output_due(&self, default_stream_interval: i64) -> bool {
        if self.finished() {
            return !self.finished_output;
        }
        if let Some(interval) = self.streaming_interval(default_stream_interval) {
            // Send the first step's tokens at once, then whenever at least
            // `interval` tokens are unsent. A speculative step appends several
            // tokens, so the output length can step over any given value;
            // counting unsent tokens doesn't depend on hitting an exact length.
            let unsent = self.output_ids.len().saturating_sub(self.send_token_offset);
            interval == 1
                || (unsent > 0 && (self.send_token_offset == 0 || unsent >= interval as usize))
        } else {
            let generated = self.output_ids.len() as i64;
            generated == 1 || generated % FORCED_STREAM_INTERVAL == 0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(max_new_tokens: i64, stop: &[i32]) -> RequestState {
        RequestState::new(
            vec![1, 2, 3],
            max_new_tokens,
            stop.iter().copied().collect(),
            true,
            None,
            false,
        )
    }

    fn reasoning(markers: Option<(i32, i32)>, implicit_closer: &[i32]) -> ReasoningGrammar {
        ReasoningGrammar {
            continues: String::new(),
            may_open: String::new(),
            schema_slot: String::new(),
            bounded: None,
            budget_slot: String::new(),
            markers,
            implicit_closer: implicit_closer.to_vec(),
            boundary: None,
        }
    }

    #[test]
    fn reasoning_usage_excludes_structural_markers() {
        let grammar = reasoning(Some((1, 2)), &[3]);
        let mut tokens = ReasoningTokens::new(&grammar, &[9, 1]);
        tokens.push([10, 11, 2, 12]);
        assert_eq!(tokens.count(), 2);

        // DeepSeek V4.1 may enter a tool block directly, without </think>.
        tokens.push([1, 13, 3, 14]);
        assert_eq!(tokens.count(), 3);
    }

    #[test]
    fn reasoning_usage_stops_at_an_implicit_closer_spelled_with_several_tokens() {
        let grammar = reasoning(Some((1, 2)), &[3, 4]);
        let mut tokens = ReasoningTokens::new(&grammar, &[9, 1]);
        // A lone 3 is reasoning; 3 then 4 is the tool block's opener, which is not.
        tokens.push([10, 3, 11, 3, 4, 12, 13]);
        assert_eq!(tokens.count(), 3);
        // A prompt that already wrote the opener ends outside the block.
        let mut after = ReasoningTokens::new(&grammar, &[1, 10, 3, 4, 12]);
        after.push([13]);
        assert_eq!(after.count(), 0);
    }

    #[test]
    fn reasoning_usage_starts_from_the_prompt_state() {
        let grammar = reasoning(Some((1, 2)), &[]);
        for (prompt, output, expected) in [
            (vec![1, 2], vec![10, 1, 11, 2, 12], 1),
            (vec![], vec![10, 1, 11], 1),
            (vec![1], vec![10, 11], 2),
        ] {
            let mut tokens = ReasoningTokens::new(&grammar, &prompt);
            tokens.push(output);
            assert_eq!(tokens.count(), expected, "prompt: {prompt:?}");
        }

        // A template without known single-token markers cannot account by
        // token id; it must not count the whole reply as reasoning.
        let mut unmarked = ReasoningTokens::new(&reasoning(None, &[]), &[]);
        unmarked.push([10, 11]);
        assert_eq!(unmarked.count(), 0);
    }

    #[test]
    fn reasoning_usage_is_independent_of_stream_chunking() {
        // The LongCat adapter supplies the ids of <longcat_think> and
        // </longcat_think>; the counter uses the same path as other parsers.
        let grammar = reasoning(Some((1, 2)), &[]);
        for (prompt, output, expected) in [
            (vec![1], vec![10, 11, 2, 12, 13], 2),
            (vec![1, 2], vec![12, 13], 0),
            (vec![], vec![1, 10, 11, 2, 12], 2),
            (vec![1, 10, 2, 12, 1], vec![10, 11], 2),
            (vec![1], vec![2, 12], 0),
        ] {
            for chunk_size in 1..=output.len() {
                let mut tokens = ReasoningTokens::new(&grammar, &prompt);
                for chunk in output.chunks(chunk_size) {
                    tokens.push(chunk.iter().copied());
                }
                assert_eq!(tokens.count(), expected, "prompt: {prompt:?}");
            }
        }
    }

    #[test]
    fn the_budget_ends_a_request_before_a_stop_token() {
        let mut request = state(2, &[7]);
        request.output_ids = vec![1, 7];
        request.check_finished(false);
        assert_eq!(request.finished_reason, Some(FinishReason::Length(2)));
    }

    #[test]
    fn a_stop_token_ends_a_request() {
        let mut request = state(10, &[7]);
        request.output_ids = vec![1];
        request.check_finished(false);
        assert!(!request.finished());
        request.output_ids.push(7);
        request.check_finished(false);
        assert_eq!(request.finished_reason, Some(FinishReason::MatchedToken(7)));
    }

    #[test]
    fn an_abort_is_final() {
        let mut request = state(10, &[]);
        request.abort("AbortReq from client", false, None);
        request.output_ids = vec![1; 20];
        request.check_finished(false);
        assert_eq!(
            request.finished_reason,
            Some(FinishReason::abort("AbortReq from client"))
        );
        assert_eq!(request.finished_reason.unwrap().wire_type(), "abort");
    }

    /// Runs `steps` decode steps that each append `tokens_per_step` tokens and
    /// returns the output lengths at which an output was sent. A send advances
    /// `send_token_offset` as `OutputProcessor::stream_state` does.
    fn sent_at(
        stream: bool,
        interval: Option<i64>,
        tokens_per_step: usize,
        steps: usize,
    ) -> Vec<usize> {
        let mut request = RequestState::new(
            vec![1, 2, 3],
            1000,
            BTreeSet::new(),
            stream,
            interval,
            false,
        );
        let mut sent = Vec::new();
        for _ in 0..steps {
            request
                .output_ids
                .extend(std::iter::repeat_n(0, tokens_per_step));
            if request.output_due(1) {
                request.send_token_offset = request.output_ids.len();
                sent.push(request.output_ids.len());
            }
        }
        sent
    }

    #[test]
    fn stream_intervals_send_once_enough_tokens_are_unsent() {
        assert_eq!(sent_at(true, None, 1, 4), [1, 2, 3, 4]);
        // An interval above one sends the first step's tokens, then every interval after.
        assert_eq!(sent_at(true, Some(3), 1, 7), [1, 4, 7]);
        // Speculative steps append several tokens, so the output length can
        // step over any given value; an output still goes out once at least an
        // interval's worth of tokens is unsent.
        assert_eq!(sent_at(true, Some(40), 4, 30), [4, 44, 84]);
        // Non-streaming requests: the first token, then every 50.
        assert_eq!(sent_at(false, None, 1, 100), [1, 50, 100]);
    }
}
