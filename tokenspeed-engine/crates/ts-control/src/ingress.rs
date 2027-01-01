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

//! Admitting a generate request off the msgpack wire: validating it against
//! what this engine serves, resolving its sampling defaults and budget, and
//! turning it into the scheduler's request.
//!
//! An invalid request is not dropped, which would leave the frontend's stream
//! open forever: it is admitted finished with an abort carrying the reason.

use std::collections::BTreeSet;

use ts_pd::{BootstrapInfo, EmbeddingItem};
use ts_scheduler::{profile, RequestSpec};
use ts_wire::{SamplingParams, StrOrList, TokenizedGenerateReqInput};

use crate::{
    grammar::{ReasoningGrammar, ThinkingBudgetTokens},
    request::{
        LogprobRequest, ReasoningTokens, RequestState, MAX_CACHE_SESSION_ID_BYTES,
        MAX_STOP_TOKEN_IDS,
    },
    sampling,
};

/// What the engine fixed at startup and every admission checks against.
#[derive(Debug, Clone)]
pub struct IngressLimits {
    /// Token ids in the vocabulary.
    pub vocab_size: i64,
    /// The model's EOS ids, which end every request not ignoring EOS.
    pub eos_token_ids: Vec<i32>,
    /// The selected sampler's exclusive finite top-k bound; `None` when
    /// that backend normalizes all positive finite values on admission.
    pub top_k_exclusive_max: Option<i64>,
    /// The longest request the engine admits, prompt and output.
    pub max_model_len: i64,
    /// The longest prompt.
    pub max_req_input_len: i64,
    /// `--enable-output-logprobs`.
    pub enable_output_logprobs: bool,
    /// A disaggregated engine: every request names its peer node.
    pub requires_bootstrap: bool,
    /// The model runs its vision tower: requests may carry multimodal
    /// inputs.
    pub multimodal: bool,
    /// Grammar-constrained decoding is on (`--grammar-backend xgrammar`).
    pub grammar: bool,
    /// How a JSON schema waits for the reasoning block; `None` without a
    /// grammar, a reasoning parser, or xgrammar's template for it.
    pub reasoning: Option<ReasoningGrammar>,
    /// The reasoning parser's token markers, independent of whether grammar
    /// constraints are enabled; `None` when the parser has no known template.
    pub reasoning_usage: Option<ReasoningGrammar>,
    /// Which logprobs beyond the sampled tokens' the engine returns.
    pub logprobs: LogprobServability,
}

/// Most top-k alternatives a request may ask for per position.
pub const MAX_TOP_LOGPROBS: i64 = 20;

/// Most token ids a request may ask prompt logprobs for, summed over the
/// lists of its `token_ids_logprob_rows`.
pub const MAX_INPUT_TOKEN_IDS_LOGPROBS: usize = 4_194_304;

/// Which logprobs an engine returns beyond the sampled tokens'
/// (`LogprobServability`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogprobServability {
    /// The model keeps every prompt row's activations
    /// (`DeviceSpecs.supports_prompt_logprobs`).
    pub supports_prompt_logprobs: bool,
    /// `--logprob-order`; the top-k alternatives need `torch`.
    pub logprob_order: String,
    /// Python's numerical configuration identifies the selected normalizer.
    pub blockwise_logprob_order: bool,
    /// Fixed graph width of the optional binary full-vocabulary output.
    pub full_vocab_top_k: usize,
    /// The engine runs pipeline stages.
    pub pipeline_parallel: bool,
    /// The engine is one role of a disaggregated deployment.
    pub disaggregated: bool,
    /// This engine runs the prompt rows (not the PD decode role).
    pub computes_prompt_logprobs: bool,
}

impl LogprobServability {
    /// Why the engine cannot compute this prompt's logprobs, or `None`.
    fn prompt_logprobs_refusal(
        &self,
        target_ids: &[i32],
        has_multimodal_inputs: bool,
        vocab_size: i64,
    ) -> Option<String> {
        if !self.supports_prompt_logprobs {
            return Some(
                "logprob_start_len >= 0 (prompt logprobs) is not supported by this engine: \
                 the model narrows its prefill rows, so it cannot score every prompt \
                 position. Use logprob_start_len=-1."
                    .to_owned(),
            );
        }
        if has_multimodal_inputs {
            return Some(
                "logprob_start_len >= 0 (prompt logprobs) is not supported for multimodal \
                 prompts; use logprob_start_len=-1."
                    .to_owned(),
            );
        }
        let outside = target_ids
            .iter()
            .any(|&id| id < 0 || i64::from(id) >= vocab_size);
        outside.then(|| {
            format!(
                "prompt logprobs need every scored target token id inside the vocabulary \
                 [0, {vocab_size}); the scored input_ids suffix contains one outside it."
            )
        })
    }

    /// Why the engine cannot return `top_logprobs_num` alternatives per
    /// position, or `None`: they are computed at the prompt rows and the
    /// token a prefill samples, so every token must be sampled in the
    /// prefill.
    fn top_logprobs_refusal(
        &self,
        top_logprobs_num: i64,
        max_new_tokens: Option<i64>,
    ) -> Option<String> {
        if !(0 < top_logprobs_num && top_logprobs_num <= MAX_TOP_LOGPROBS) {
            return Some(format!(
                "top_logprobs_num must be between 1 and {MAX_TOP_LOGPROBS}, got \
                 {top_logprobs_num}."
            ));
        }
        if max_new_tokens.unwrap_or(0) > 1 {
            return Some(
                "top_logprobs_num > 0 needs max_new_tokens <= 1: top-k logprobs are \
                 computed for the prompt and the token a prefill samples, not for decode \
                 steps."
                    .to_owned(),
            );
        }
        self.alternatives_refusal("top_logprobs_num > 0")
    }

    /// Why the engine cannot score `rows`, a request's own token ids per
    /// scored prompt position (`token_ids_logprob_rows`), or `None`.
    fn token_ids_logprob_rows_refusal(
        &self,
        rows: &[Vec<i32>],
        start: i64,
        input_len: i64,
        vocab_size: i64,
    ) -> Option<String> {
        // The default start (-1) scores no prompt position, so the lists
        // have none to belong to: name the missing option, not a count.
        if start < 0 {
            return Some("token_ids_logprob_rows needs logprob_start_len >= 0.".to_owned());
        }
        let scored = input_len - start - 1;
        let shape = || {
            format!(
                "token_ids_logprob_rows must be {} lists (len(input_ids) - logprob_start_len \
                 - 1, with logprob_start_len >= 0) of token ids in [0, {vocab_size}).",
                scored.max(0)
            )
        };
        if rows.len() as i64 != scored {
            return Some(shape());
        }
        // The cap before the id scan: an oversized request costs only its
        // list lengths.
        let requested: usize = rows.iter().map(Vec::len).sum();
        if requested > MAX_INPUT_TOKEN_IDS_LOGPROBS {
            return Some(format!(
                "token_ids_logprob_rows asks for {requested} token ids; at most \
                 {MAX_INPUT_TOKEN_IDS_LOGPROBS} fit one request. Split the rows across \
                 requests."
            ));
        }
        let outside = |id: &i32| *id < 0 || i64::from(*id) >= vocab_size;
        if rows.iter().flatten().any(outside) {
            return Some(shape());
        }
        self.alternatives_refusal("token_ids_logprob_rows")
    }

    /// Why the engine cannot return logprobs of tokens other than the scored
    /// one (`what`: the top-k alternatives, or a request's own token ids),
    /// or `None`: both are read from torch's log-softmax at the prompt rows.
    fn alternatives_refusal(&self, what: &str) -> Option<String> {
        if self.logprob_order != "torch" {
            return Some(format!(
                "{what} needs --logprob-order torch, not {}.",
                self.logprob_order
            ));
        }
        if self.pipeline_parallel {
            return Some(format!(
                "{what} is not supported with pipeline parallelism."
            ));
        }
        if self.disaggregated {
            return Some(format!(
                "{what} is not supported with disaggregated prefill and decode."
            ));
        }
        None
    }
}

/// An admitted request.
#[derive(Debug, Clone)]
pub struct Admission {
    /// Request id.
    pub rid: String,
    /// What the scheduler admits.
    pub spec: RequestSpec,
    /// The control plane's state.
    pub state: RequestState,
    /// The resolved sampling parameters, for the data plane.
    pub sampling_params: SamplingParams,
    /// PD: where the request's peer node reaches it.
    pub bootstrap: Option<BootstrapInfo>,
    /// Its multimodal inputs, for the data plane, which owns the feature
    /// records: the wire frames of a generate request carrying only them.
    pub multimodal: Option<Vec<bytes::Bytes>>,
    /// Producer handoff owned by the frontend rank until all readers attach.
    pub image_shm: Option<std::sync::Arc<crate::image_shm::ImageClaim>>,
    /// EPD: the items whose embeddings an encode node computes (an item
    /// names its encode handshake), which must land before it is scheduled.
    pub embeddings: Vec<EmbeddingItem>,
    /// What its output is held to, if anything.
    pub constraint: Option<Constraint>,
}

/// What an admitted request's output is held to: at most one matcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Constraint {
    /// A grammar, compiled before scheduling; a JSON schema's also carries
    /// the thinking budget.
    Grammar(crate::grammar::GrammarKey),
    /// A thinking budget with no grammar to carry it.
    ThinkingBudget {
        /// The block's markers.
        tokens: ThinkingBudgetTokens,
        /// Most tokens the block may hold.
        budget: u64,
    },
}

/// The outcome of admitting one request.
#[derive(Debug, Clone)]
pub enum Admitted {
    /// Schedule it.
    Run(Box<Admission>),
    /// It is already finished with an abort; send the client its final
    /// output.
    Refused {
        /// Request id.
        rid: String,
        /// The finished state.
        state: Box<RequestState>,
    },
}

/// Admit `request`, or `None` if it carries no single request id to answer.
pub fn admit(mut request: TokenizedGenerateReqInput, limits: &IngressLimits) -> Option<Admitted> {
    let _span = profile::span("ingress::admit");
    let rid = match request.rid.take() {
        Some(StrOrList::One(rid)) => rid,
        _ => {
            tracing::warn!("dropping a generate request without a single request id");
            return None;
        }
    };
    let view = request_view(&request, limits);
    let bootstrap = bootstrap_info(&request);
    let metric_media = limits.multimodal.then(|| {
        use ts_metrics::RequestMedia;
        match request.multimodal_inputs.as_ref() {
            Some(inputs)
                if inputs.mm_items.iter().any(|item| {
                    item.modality == ts_wire::Modality::Video
                        || item
                            .model_specific_data
                            .get("metric_has_video")
                            .is_some_and(|flag| {
                                matches!(flag.dtype.as_str(), "int64" | "<i8")
                                    && flag.shape == [1]
                                    && flag.data.as_ref() == 1i64.to_le_bytes()
                            })
                }) =>
            {
                RequestMedia::Video
            }
            Some(inputs) if !inputs.mm_items.is_empty() => RequestMedia::Multimodal,
            _ => RequestMedia::Text,
        }
    });
    let prompt_len = view.input_len;
    let embeddings = request
        .multimodal_inputs
        .as_ref()
        .map_or(Ok(Vec::new()), |inputs| embedding_items(inputs, prompt_len));
    let multimodal = request.multimodal_inputs.take().map(|inputs| {
        // Only the data plane reads them; it decodes them as the wire does.
        let carrier = TokenizedGenerateReqInput {
            multimodal_inputs: Some(inputs),
            ..TokenizedGenerateReqInput::new(&rid, SamplingParams::default())
        };
        ts_wire::EngineRequest::Add(Box::new(carrier)).to_frames()
    });
    let mut params = request.sampling_params;
    sampling::resolve(&mut params, &rid);
    let prompt = request.input_ids.as_deref().unwrap_or_default();
    let thinking_budget = thinking_budget_of(&params, prompt, limits);
    // Judged on the grammar fields as sent: deferring the schema rewrites them.
    let budget_refusal = thinking_budget_refusal(&params, prompt, limits);
    // A budget goes into the JSON schema's grammar, if the request has one.
    let deferred = match (&limits.reasoning, &budget_refusal) {
        (Some(reasoning), None) => reasoning.defer_schema(
            &mut params,
            prompt,
            thinking_budget.as_ref().map(|(_, budget)| *budget),
        ),
        (Some(reasoning), Some(_)) => reasoning.defer_schema(&mut params, prompt, None),
        (None, _) => Ok(false),
    };
    let (unanswerable, budget_merged) = match deferred {
        Ok(merged) => (None, merged),
        Err(reason) => (Some(reason), false),
    };
    // A merged budget is enforced by the JSON schema's grammar from here on.
    let thinking_budget = if budget_merged { None } else { thinking_budget };
    // Checked as the client sent them: the context clamp below is the
    // engine's, so `min_new_tokens` is bounded by the budget asked for, not
    // the one the context leaves (the request then finishes at its length).
    let invalid = request
        .validation_error
        .clone()
        .or_else(|| embeddings.as_ref().err().cloned())
        .or(unanswerable)
        .or_else(|| {
            request
                .cache_session_id
                .as_ref()
                .filter(|id| id.len() > MAX_CACHE_SESSION_ID_BYTES)
                .map(|_| {
                    format!(
                        "cache_session_id exceeds the limit of {MAX_CACHE_SESSION_ID_BYTES} UTF-8 bytes"
                    )
                })
        })
        .or_else(|| {
            request
                .cache_group_id
                .as_ref()
                .filter(|id| id.len() > MAX_CACHE_SESSION_ID_BYTES)
                .map(|_| {
                    format!(
                        "cache_group_id exceeds the limit of {MAX_CACHE_SESSION_ID_BYTES} UTF-8 bytes"
                    )
                })
        })
        .or_else(|| {
            (request.shared_prefix_tokens.len() > 64 || request.shared_prefix_tokens.iter().any(|&boundary|
                boundary <= 0 || boundary as usize >= request.input_ids.as_ref().map_or(0, Vec::len)))
                .then(|| "shared_prefix_tokens requires at most 64 positive boundaries shorter than the input".to_owned())
        })
        .or(budget_refusal)
        .or_else(|| {
            refusal(
                &view,
                request.input_ids.as_deref().unwrap_or_default(),
                request.token_ids_logprob_rows.as_deref(),
                &params,
                limits,
            )
        });

    let prompt_len = request.input_ids.as_ref().map_or(0, Vec::len) as i64;
    let stop_token_ids: BTreeSet<i32> = if params.ignore_eos {
        BTreeSet::new()
    } else {
        let own = params.stop_token_ids.iter().flatten().map(|&id| id as i32);
        own.chain(limits.eos_token_ids.iter().copied()).collect()
    };
    // Clamp the budget to the usable request length. Input admission
    // already reserves the first decode/verify window behind the prompt,
    // so that reserve is not subtracted again here.
    let max_req_len = limits.max_model_len;
    let max_new_tokens = params
        .max_new_tokens
        .unwrap_or(1 << 30)
        .min(max_req_len - prompt_len);
    params.max_new_tokens = Some(max_new_tokens);
    let mut state = RequestState::new(
        request.input_ids.clone().unwrap_or_default(),
        max_new_tokens,
        stop_token_ids,
        request.stream,
        params.stream_interval,
        request.return_logprob,
    );
    state.metric_media = metric_media;
    state.reasoning_tokens = limits
        .reasoning_usage
        .as_ref()
        .map(|grammar| ReasoningTokens::new(grammar, &state.prompt_ids));
    if request
        .peer_holder
        .as_ref()
        .is_some_and(|holder| !holder.is_empty())
    {
        state.peer_usage = Some(crate::request::PeerUsage {
            expected: request.peer_expected_tokens,
            disposition: "not_attempted",
            ..Default::default()
        });
    }
    state.created_time = request.created_time;
    state.session_id = request
        .session_params
        .as_ref()
        .and_then(|session| session.id.clone());

    if invalid.is_none() && request.return_logprob {
        // Moved, not copied: the plan reads them until the prompt logprobs
        // are final. Set first: the value slots follow their presence.
        state.token_ids_logprob_rows = request.token_ids_logprob_rows.take();
        state.set_logprobs(LogprobRequest {
            start: view.logprob_start_len,
            top_logprobs_num: view.top_logprobs_num.max(0) as usize,
            computes_prompt_logprobs: limits.logprobs.computes_prompt_logprobs,
        });
        if view.full_vocab_topk {
            state.full_vocab_top_k = limits.logprobs.full_vocab_top_k;
            state.full_vocab_topk_vocab_size = limits.vocab_size;
            state.output_top_logprobs = None;
        }
    }
    let refusal = invalid
        .map(|reason| format!("Invalid request: {reason}"))
        .or_else(|| {
            request
                .session_params
                .as_ref()
                .and_then(|session| session.id.as_ref())
                .map(|id| format!("Invalid request: session id {id} does not exist"))
        })
        .or_else(|| too_many_stop_token_ids(&state, &params))
        .or_else(|| {
            (limits.requires_bootstrap && bootstrap.is_none()).then(|| {
                "Invalid request: a disaggregated engine needs the request's bootstrap \
                 host, port and room"
                    .to_owned()
            })
        });
    if let Some(message) = refusal {
        tracing::warn!(rid, %message, "refusing request");
        // Every refusal is the request's own error, which the frontend
        // answers as a client one (400).
        state.abort(&message, true, Some(400));
        return Some(Admitted::Refused {
            rid,
            state: Box::new(state),
        });
    }

    let spec = RequestSpec {
        request_id: rid.clone(),
        // Registration allocates this after all admission checks have passed.
        admission_id: 0,
        session_id: request.cache_session_id.unwrap_or_default(),
        cache_group_id: request.cache_group_id.unwrap_or_default(),
        shared_prefix_tokens: request.shared_prefix_tokens,
        peer_holder: request.peer_holder.unwrap_or_default(),
        tokens: request.input_ids.unwrap_or_default(),
        max_new_tokens: max_new_tokens.clamp(0, i64::from(i32::MAX)) as i32,
        // Prompt logprobs need logits from their start on, so the admission
        // probe may not match those positions from the prefix cache.
        max_cached_prefix_tokens: if state.wants_input_logprobs() {
            state.logprob_start_len as i32
        } else {
            i32::MAX
        },
    };
    // A budget that binds either went into the JSON schema's grammar or has no
    // grammar to share the request with: the refusal keeps every other case out.
    let constraint = match (crate::grammar::GrammarKey::of(&params), thinking_budget) {
        (Some(key), _) => Some(Constraint::Grammar(key)),
        (None, Some((tokens, budget))) => Some(Constraint::ThinkingBudget { tokens, budget }),
        (None, None) => None,
    };
    Some(Admitted::Run(Box::new(Admission {
        rid,
        spec,
        state,
        sampling_params: params,
        bootstrap,
        multimodal,
        image_shm: None,
        embeddings: embeddings.unwrap_or_default(),
        constraint,
    })))
}

/// The block markers a budget is enforced with; none without a reasoning
/// parser whose markers are single tokens.
fn thinking_tokens(limits: &IngressLimits) -> Option<ThinkingBudgetTokens> {
    limits.reasoning_usage.as_ref()?.thinking_tokens()
}

/// The request's budget, if its prompt ends inside an open block.
fn thinking_budget_of(
    params: &SamplingParams,
    prompt: &[i32],
    limits: &IngressLimits,
) -> Option<(ThinkingBudgetTokens, u64)> {
    let tokens = thinking_tokens(limits)?;
    let budget = u64::try_from(params.thinking_budget?).ok()?;
    tokens
        .prompt_opens_block(prompt)
        .then_some((tokens, budget))
}

/// Why the request's `thinking_budget` cannot be honoured, or `None`. A budget
/// with nothing to bound is ignored; one that binds is refused rather than
/// dropped when no bitmask carries it or another grammar constrains the block.
fn thinking_budget_refusal(
    params: &SamplingParams,
    input_ids: &[i32],
    limits: &IngressLimits,
) -> Option<String> {
    let budget = params.thinking_budget?;
    if budget < 0 {
        return Some(format!("thinking_budget must be at least 0, got {budget}."));
    }
    let tokens = thinking_tokens(limits)?;
    if !tokens.prompt_opens_block(input_ids) {
        return None;
    }
    if !limits.grammar {
        return Some(
            "thinking_budget is enforced through the grammar bitmask, which \
             --grammar-backend none turns off; start the server with --grammar-backend xgrammar"
                .to_owned(),
        );
    }
    if [&params.regex, &params.ebnf, &params.structural_tag]
        .iter()
        .any(|grammar| grammar.is_some())
    {
        return Some(
            "thinking_budget cannot be combined with regex, ebnf or structural_tag: they \
             constrain the reply from its first token, the reasoning block included"
                .to_owned(),
        );
    }
    // A JSON schema waits for the block, except a json_object response
    // (`$$ANY$$`) and a schema that is not JSON.
    let deferrable = |schema: &str| {
        schema != "$$ANY$$" && serde_json::from_str::<serde_json::Value>(schema).is_ok()
    };
    params
        .json_schema
        .as_deref()
        .is_some_and(|schema| !deferrable(schema))
        .then(|| {
            "thinking_budget can be combined with a JSON schema, but not with a json_object \
         response or a schema that is not valid JSON: those constrain the reply from its \
         first token, the reasoning block included"
                .to_owned()
        })
}

/// EPD: the items naming an encode node's handshake (`bootstrap_room`,
/// `bootstrap_host`, `bootstrap_port`), with their embeddings' rows: one per
/// token of the item's ranges (`_item_token_count`).
fn embedding_items(
    inputs: &ts_wire::MultimodalInputs,
    prompt_len: Option<usize>,
) -> Result<Vec<EmbeddingItem>, String> {
    let mut items = Vec::new();
    for (index, item) in inputs.mm_items.iter().enumerate() {
        // Every item's ranges index the prompt through the same pad and
        // scatter paths, handshake or not; validate them before deciding
        // whether this item is encoded elsewhere.
        let (rows, max_end) = item
            .offsets
            .iter()
            .flatten()
            .try_fold((0i64, None::<i64>), |(total, max_end), &(start, end)| {
                let count = end.checked_sub(start)?.checked_add(1)?;
                // A range covers at least one row of the prompt; a reversed
                // or negative one is malformed, not an empty item (an item
                // with no rows has an empty offsets list).
                if start < 0 || count <= 0 {
                    return None;
                }
                let total = total.checked_add(count)?;
                let max_end = Some(max_end.map_or(end, |seen: i64| seen.max(end)));
                Some((total, max_end))
            })
            .ok_or_else(|| {
                format!("item {index}'s token ranges are invalid or overflow their row count")
            })?;
        // A range must land inside the prompt: the embedder would otherwise
        // extend the prompt's token list (the pad rewrite assigns past its
        // end) or scatter only part of the item.
        if let Some(prompt_len) = prompt_len {
            let limit = i64::try_from(prompt_len).unwrap_or(i64::MAX);
            if max_end.is_some_and(|end| end >= limit) {
                return Err(format!(
                    "item {index}'s token ranges are outside the prompt"
                ));
            }
        }
        let Some(handshake) = &item.encode_handshake else {
            continue;
        };
        let field = |key: &str| handshake.get(&ts_wire::Value::from(key));
        let integer = |key: &str| match field(key) {
            Some(ts_wire::Value::Int(value)) => Some(*value),
            _ => None,
        };
        let malformed = || format!("item {index}'s encode handshake is malformed");
        let host = match field("bootstrap_host") {
            Some(ts_wire::Value::Str(host)) => host.clone(),
            _ => return Err(malformed()),
        };
        let port = integer("bootstrap_port")
            .and_then(|port| port.narrow::<u16>("a port").ok())
            .ok_or_else(malformed)?;
        let room = integer("bootstrap_room")
            .and_then(|room| room.narrow::<u64>("a room").ok())
            .ok_or_else(malformed)?;
        items.push(EmbeddingItem {
            index,
            host,
            port,
            room,
            rows,
        });
    }
    Ok(items)
}

/// The request's PD bootstrap fields, if it names all three.
fn bootstrap_info(request: &TokenizedGenerateReqInput) -> Option<BootstrapInfo> {
    Some(BootstrapInfo {
        host: request.bootstrap_host.clone()?,
        port: u16::try_from(request.bootstrap_port?).ok()?,
        room: request.bootstrap_room?,
    })
}

/// The request fields the checks read, taken before the sampling parameters
/// move out.
struct RequestView {
    input_len: Option<usize>,
    has_multimodal_inputs: bool,
    return_logprob: bool,
    top_logprobs_num: i64,
    full_vocab_topk: bool,
    has_token_ids_logprob: bool,
    logprob_start_len: i64,
    /// The budget the request asked for, before it is clamped.
    max_new_tokens: Option<i64>,
    unsupported: Option<&'static str>,
}

fn request_view(request: &TokenizedGenerateReqInput, limits: &IngressLimits) -> RequestView {
    let unsupported = if request.multimodal_inputs.is_some() && !limits.multimodal {
        Some("multimodal inputs need a multimodal model (not --language-model-only)")
    } else if request.input_embeds.is_some() {
        Some("input embeddings are not supported by this engine host")
    } else if request.custom_logit_processor.is_some() {
        Some("custom logit processors are not supported by this engine host")
    } else if request.return_hidden_states {
        Some("hidden states are not supported by this engine host")
    } else {
        None
    };
    RequestView {
        input_len: request.input_ids.as_ref().map(Vec::len),
        has_multimodal_inputs: request.multimodal_inputs.is_some(),
        return_logprob: request.return_logprob,
        top_logprobs_num: request.top_logprobs_num,
        full_vocab_topk: request.return_full_vocab_topk,
        has_token_ids_logprob: request
            .token_ids_logprob
            .as_ref()
            .is_some_and(|ids| !ids.is_empty()),
        logprob_start_len: request.logprob_start_len,
        max_new_tokens: request.sampling_params.max_new_tokens,
        unsupported,
    }
}

/// Why a request cannot run, or `None`.
fn refusal(
    request: &RequestView,
    input_ids: &[i32],
    token_ids_logprob_rows: Option<&[Vec<i32>]>,
    params: &SamplingParams,
    limits: &IngressLimits,
) -> Option<String> {
    if params.n != 1 {
        return Some(format!(
            "n={} is not supported on the msgpack wire; the frontend must fan out n > 1 itself",
            params.n
        ));
    }
    if let Some(reason) = request.unsupported {
        return Some(reason.to_owned());
    }
    let Some(input_len) = request.input_len else {
        return Some("a request needs prompt token ids".to_owned());
    };
    if input_len as i64 > limits.max_req_input_len {
        return Some(format!(
            "the prompt has {input_len} tokens; this engine admits at most {}",
            limits.max_req_input_len
        ));
    }
    if request.full_vocab_topk {
        let k = limits.logprobs.full_vocab_top_k;
        if !request.return_logprob
            || !(1..=128).contains(&k)
            || !limits.logprobs.blockwise_logprob_order
            || request.top_logprobs_num != k as i64
            || k as i64 > limits.vocab_size
            || limits.logprobs.pipeline_parallel
        {
            return Some("binary full-vocabulary top-k requires output logprobs, no pipeline, and top_logprobs_num equal to --full-vocab-top-k".to_owned());
        }
        if request.logprob_start_len >= 0 && request.logprob_start_len < input_len as i64 - 1 {
            return Some("binary full-vocabulary top-k reports output positions only".to_owned());
        }
        if params.temperature != 1.0
            || params.top_p != 1.0
            || params.min_p != 0.0
            || (params.top_k != -1 && params.top_k < limits.vocab_size)
            || params.frequency_penalty != 0.0
            || params.presence_penalty != 0.0
            || params.repetition_penalty != 1.0
            || params.min_new_tokens != 0
            || params.json_schema.is_some()
            || params.regex.is_some()
            || params.ebnf.is_some()
            || params.structural_tag.is_some()
            || params.thinking_budget.is_some()
            || params.logit_bias.as_ref().is_some_and(|v| !v.0.is_empty())
            || params
                .custom_params
                .as_ref()
                .is_some_and(|v| !v.0.is_empty())
        {
            return Some("binary full-vocabulary top-k requires the original temperature-1 model distribution without truncation, penalties, constraints or processors".to_owned());
        }
    }
    if token_ids_logprob_rows.is_some() && !request.return_logprob {
        return Some("token_ids_logprob_rows needs return_logprob=true.".to_owned());
    }
    if request.return_logprob {
        if !limits.enable_output_logprobs {
            return Some(
                "logprobs were requested but the server was started without \
                 --enable-output-logprobs"
                    .to_owned(),
            );
        }
        if request.top_logprobs_num != 0 && !request.full_vocab_topk {
            if let Some(reason) = limits
                .logprobs
                .top_logprobs_refusal(request.top_logprobs_num, request.max_new_tokens)
            {
                return Some(reason);
            }
        }
        if request.has_token_ids_logprob {
            return Some("token_ids_logprob is not supported yet".to_owned());
        }
        let start = request.logprob_start_len;
        let input_len = input_len as i64;
        if start < -1 {
            return Some(format!(
                "logprob_start_len must be -1 or >= 0, got {start}."
            ));
        }
        if start >= input_len {
            return Some(format!(
                "logprob_start_len ({start}) must be smaller than the prompt length ({input_len})."
            ));
        }
        if let Some(rows) = token_ids_logprob_rows {
            if let Some(reason) = limits.logprobs.token_ids_logprob_rows_refusal(
                rows,
                start,
                input_len,
                limits.vocab_size,
            ) {
                return Some(reason);
            }
        }
        if start >= 0 && start < input_len - 1 {
            // A scored row predicts the next token. Earlier context may use
            // input-only ids that the output head cannot score.
            if let Some(reason) = limits.logprobs.prompt_logprobs_refusal(
                &input_ids[start as usize + 1..],
                request.has_multimodal_inputs,
                limits.vocab_size,
            ) {
                return Some(reason);
            }
        }
    }
    let constrained = [
        &params.json_schema,
        &params.regex,
        &params.ebnf,
        &params.structural_tag,
    ];
    if !limits.grammar && constrained.iter().any(|grammar| grammar.is_some()) {
        return Some(
            "Grammar-based generation (json_schema, regex, ebnf, structural_tag) is not \
             supported when the server is launched with --grammar-backend none"
                .to_owned(),
        );
    }
    let has_stop_strings =
        matches!(&params.stop_strs, Some(StrOrList::Many(stops)) if !stops.is_empty());
    if has_stop_strings {
        return Some(
            "stop strings are not matched on the msgpack wire; the frontend matches them \
             and sends stop_token_ids only"
                .to_owned(),
        );
    }
    // The sampler's stop table holds 32-bit ids: refuse an id outside the
    // vocabulary here, before admission narrows it.
    if let Some(id) = params
        .stop_token_ids
        .iter()
        .flatten()
        .find(|&&id| !(0..limits.vocab_size).contains(&id))
    {
        return Some(format!(
            "stop_token_ids must be in [0, {}], got {id}.",
            limits.vocab_size - 1
        ));
    }
    sampling::verify_with_top_k_limit(params, limits.vocab_size, limits.top_k_exclusive_max).err()
}

/// More stop tokens than the sampler's stop table holds.
fn too_many_stop_token_ids(state: &RequestState, params: &SamplingParams) -> Option<String> {
    let count = state.stop_token_ids.len();
    if count <= MAX_STOP_TOKEN_IDS {
        return None;
    }
    let own: BTreeSet<i32> = params
        .stop_token_ids
        .iter()
        .flatten()
        .map(|&id| id as i32)
        .collect();
    let model = state.stop_token_ids.difference(&own).count();
    Some(format!(
        "Invalid request: {count} stop token ids exceed the limit of {MAX_STOP_TOKEN_IDS}, \
         which includes the model's {model} EOS ids; pass at most {} other stop_token_ids",
        MAX_STOP_TOKEN_IDS - model
    ))
}

#[cfg(test)]
mod tests {
    use ts_wire::{Modality, MultimodalDataItem, MultimodalInputs, Value};

    use super::*;
    use crate::{json_framing::MessageBoundary, request::FinishReason};

    fn limits() -> IngressLimits {
        IngressLimits {
            vocab_size: 1000,
            eos_token_ids: vec![2],
            top_k_exclusive_max: Some(sampling::TOP_K_FUSED_MAX),
            max_model_len: 100,
            max_req_input_len: 90,
            enable_output_logprobs: false,
            requires_bootstrap: false,
            multimodal: false,
            grammar: false,
            reasoning: None,
            reasoning_usage: None,
            logprobs: LogprobServability {
                full_vocab_top_k: 0,
                supports_prompt_logprobs: true,
                logprob_order: "torch".to_owned(),
                blockwise_logprob_order: false,
                pipeline_parallel: false,
                disaggregated: false,
                computes_prompt_logprobs: true,
            },
        }
    }

    fn request(
        rid: &str,
        input_ids: Vec<i32>,
        params: SamplingParams,
    ) -> TokenizedGenerateReqInput {
        TokenizedGenerateReqInput {
            input_ids: Some(input_ids),
            stream: true,
            ..TokenizedGenerateReqInput::new(rid, params)
        }
    }

    fn refused_message(admitted: Admitted) -> String {
        match admitted {
            Admitted::Refused { state, .. } => match state.finished_reason {
                Some(FinishReason::Abort {
                    message,
                    status_code,
                    ..
                }) => {
                    // Every refusal is a client error.
                    assert_eq!(status_code, Some(400), "{message}");
                    message
                }
                other => panic!("expected an abort, got {other:?}"),
            },
            Admitted::Run(admission) => panic!("expected a refusal, admitted {}", admission.rid),
        }
    }

    #[test]
    fn nonfinite_temperatures_are_refused_before_batching() {
        for limit in [Some(sampling::TOP_K_FUSED_MAX), None] {
            let limits = IngressLimits {
                top_k_exclusive_max: limit,
                ..limits()
            };
            for temperature in [f64::NAN, 1.0, f64::INFINITY, 0.0, f64::NEG_INFINITY] {
                let params = SamplingParams {
                    temperature,
                    ..Default::default()
                };
                let result = admit(request("r", vec![1], params), &limits).unwrap();
                if temperature.is_finite() {
                    assert!(matches!(result, Admitted::Run(_)));
                } else {
                    assert!(refused_message(result).contains("temperature must be finite"));
                }
            }
        }
    }

    #[test]
    fn finite_top_k_admission_uses_the_selected_sampler_bound() {
        let backend_normalizes = IngressLimits {
            top_k_exclusive_max: None,
            ..limits()
        };
        for top_k in [1, 127, 128, 4095, 4096, 4097, 163840, 1_i64 << 40, -1] {
            let params = SamplingParams {
                temperature: 1.0,
                top_k,
                ..Default::default()
            };
            let Some(Admitted::Run(admission)) =
                admit(request("npu", vec![1], params.clone()), &backend_normalizes)
            else {
                panic!("backend must receive top_k={top_k}");
            };
            // Only the selected sampling backend clamps its device pool.
            assert_eq!(
                admission.sampling_params.top_k,
                if top_k == -1 {
                    sampling::TOP_K_DISABLED
                } else {
                    top_k
                }
            );
            let gpu = admit(request("gpu", vec![1], params), &limits()).unwrap();
            if top_k != -1 && top_k >= sampling::TOP_K_FUSED_MAX {
                assert!(refused_message(gpu).contains("top_k must be < 128"));
            } else {
                assert!(matches!(gpu, Admitted::Run(_)));
            }
        }
        for top_k in [0, -2] {
            let params = SamplingParams {
                top_k,
                ..Default::default()
            };
            let refusal = admit(request("invalid", vec![1], params), &backend_normalizes).unwrap();
            assert!(refused_message(refusal).contains("top_k must be -1 (disable), or at least 1"));
        }
    }

    #[test]
    fn an_admitted_request_has_its_budget_and_stop_tokens() {
        let params = SamplingParams {
            max_new_tokens: Some(8),
            stop_token_ids: Some(vec![9]),
            ..Default::default()
        };
        let Some(Admitted::Run(admission)) = admit(request("r1", vec![1, 2, 3], params), &limits())
        else {
            panic!("expected admission");
        };
        assert_eq!(admission.spec.tokens, [1, 2, 3]);
        assert_eq!(admission.spec.max_new_tokens, 8);
        assert_eq!(admission.state.stop_token_ids, BTreeSet::from([2, 9]));
        assert_eq!(admission.state.stop_criteria().token_limit, 11);
        assert!(admission.sampling_params.is_normalized);
    }

    #[test]
    fn cache_session_ids_preserve_bounded_tags_and_refuse_oversized_tags() {
        for session_id in [
            None,
            Some(String::new()),
            Some("s".repeat(4095)),
            Some("s".repeat(4096)),
            Some("🦀".repeat(1024)),
        ] {
            let mut request = request("r1", vec![1, 2, 3], SamplingParams::default());
            request.cache_session_id = session_id.clone();
            let Some(Admitted::Run(admission)) = admit(request, &limits()) else {
                panic!("expected admission for a bounded session id");
            };
            assert_eq!(admission.spec.session_id, session_id.unwrap_or_default());
            assert_eq!(admission.spec.tokens, [1, 2, 3]);
        }
        for session_id in ["s".repeat(4097), format!("{}s", "🦀".repeat(1024))] {
            let mut request = request("r1", vec![1, 2, 3], SamplingParams::default());
            request.cache_session_id = Some(session_id);
            let message = refused_message(admit(request, &limits()).unwrap());
            assert!(message.contains("cache_session_id"), "{message}");
            assert!(message.contains("4096 UTF-8 bytes"), "{message}");
        }
    }

    #[test]
    fn shared_prefix_hints_are_bounded_and_preserve_normal_admission() {
        let mut valid = request("r1", vec![1, 2, 3, 4], SamplingParams::default());
        valid.shared_prefix_tokens = vec![1, 3];
        let Some(Admitted::Run(admission)) = admit(valid, &limits()) else {
            panic!("expected valid hints")
        };
        assert_eq!(admission.spec.shared_prefix_tokens, [1, 3]);
        assert_eq!(admission.spec.max_cached_prefix_tokens, i32::MAX);
        for hints in [vec![0], vec![-1], vec![4], vec![1; 65]] {
            let mut invalid = request("r1", vec![1, 2, 3, 4], SamplingParams::default());
            invalid.shared_prefix_tokens = hints;
            assert!(refused_message(admit(invalid, &limits()).unwrap())
                .contains("shared_prefix_tokens"));
        }
    }

    #[test]
    fn cache_groups_do_not_replace_sessions_or_change_tokens() {
        for group_id in [
            None,
            Some(String::new()),
            Some("g".repeat(4096)),
            Some("🦀".repeat(1024)),
        ] {
            let mut request = request("r1", vec![1, 2, 3], SamplingParams::default());
            request.cache_session_id = Some("independent-session".to_owned());
            request.cache_group_id = group_id.clone();
            let Some(Admitted::Run(admission)) = admit(request, &limits()) else {
                panic!("expected admission for a bounded cache group");
            };
            assert_eq!(admission.spec.session_id, "independent-session");
            assert_eq!(admission.spec.cache_group_id, group_id.unwrap_or_default());
            assert_eq!(admission.spec.tokens, [1, 2, 3]);
        }
        for group_id in ["g".repeat(4097), format!("{}g", "🦀".repeat(1024))] {
            let mut request = request("r1", vec![1, 2, 3], SamplingParams::default());
            request.cache_group_id = Some(group_id);
            let message = refused_message(admit(request, &limits()).unwrap());
            assert!(message.contains("cache_group_id"), "{message}");
        }
    }

    #[test]
    fn the_budget_is_clamped_to_the_context() {
        let limits = IngressLimits {
            max_req_input_len: 99,
            ..limits()
        };
        for (prompt_len, requested, expected) in [
            (50, None, 50),
            (99, Some(1), 1),
            (99, None, 1),
            (99, Some(0), 0),
        ] {
            let params = SamplingParams {
                max_new_tokens: requested,
                ..Default::default()
            };
            let Some(Admitted::Run(admission)) =
                admit(request("r1", vec![0; prompt_len], params), &limits)
            else {
                panic!("expected admission");
            };
            assert_eq!(admission.spec.max_new_tokens, expected);
            assert_eq!(
                admission.sampling_params.max_new_tokens,
                Some(i64::from(expected))
            );
        }
    }

    #[test]
    fn min_new_tokens_is_checked_against_the_budget_asked_for() {
        // The context leaves 10 tokens of the 50 asked for: the request runs
        // to its length rather than being refused over a budget the client
        // never sent.
        let params = SamplingParams {
            max_new_tokens: Some(50),
            min_new_tokens: 20,
            ..Default::default()
        };
        let Some(Admitted::Run(admission)) = admit(request("r1", vec![0; 90], params), &limits())
        else {
            panic!("expected admission");
        };
        assert_eq!(admission.spec.max_new_tokens, 10);
        assert_eq!(admission.sampling_params.max_new_tokens, Some(10));

        let params = SamplingParams {
            max_new_tokens: Some(10),
            min_new_tokens: 20,
            ..Default::default()
        };
        assert!(
            refused_message(admit(request("r2", vec![1], params), &limits()).unwrap())
                .contains("min_new_tokens must be in (0, max_new_tokens(10)]")
        );
    }

    #[test]
    fn ignore_eos_drops_every_stop_token() {
        let params = SamplingParams {
            ignore_eos: true,
            stop_token_ids: Some(vec![9]),
            ..Default::default()
        };
        let Some(Admitted::Run(admission)) = admit(request("r1", vec![1], params), &limits())
        else {
            panic!("expected admission");
        };
        assert!(admission.state.stop_token_ids.is_empty());
    }

    #[test]
    fn invalid_requests_finish_with_the_reason() {
        let bad_top_p = SamplingParams {
            top_p: 0.0,
            ..Default::default()
        };
        assert!(
            refused_message(admit(request("a", vec![1], bad_top_p), &limits()).unwrap())
                .contains("top_p")
        );

        let with_stop = SamplingParams {
            stop: Some(StrOrList::One("x".into())),
            ..Default::default()
        };
        assert!(
            refused_message(admit(request("b", vec![1], with_stop), &limits()).unwrap())
                .contains("stop strings")
        );

        let logprobs = TokenizedGenerateReqInput {
            return_logprob: true,
            ..request("c", vec![1], SamplingParams::default())
        };
        assert!(refused_message(admit(logprobs, &limits()).unwrap())
            .contains("--enable-output-logprobs"));

        let too_long = request("d", vec![0; 91], SamplingParams::default());
        assert!(refused_message(admit(too_long, &limits()).unwrap()).contains("at most 90"));

        let fan_out = SamplingParams {
            n: 2,
            ..Default::default()
        };
        assert!(
            refused_message(admit(request("e", vec![1], fan_out), &limits()).unwrap())
                .contains("n=2")
        );

        let constrained = SamplingParams {
            regex: Some("[a-z]+".into()),
            ..Default::default()
        };
        assert!(
            refused_message(admit(request("g", vec![1], constrained), &limits()).unwrap())
                .contains("--grammar-backend none")
        );

        let many_stops = SamplingParams {
            stop_token_ids: Some((10..30).collect()),
            ..Default::default()
        };
        let message = refused_message(admit(request("f", vec![1], many_stops), &limits()).unwrap());
        assert!(
            message.contains("21 stop token ids") && message.contains("at most 15"),
            "{message}"
        );
    }

    #[test]
    fn a_json_schema_waits_for_the_reasoning_block() {
        let reasoning = ReasoningGrammar {
            continues: r#"{"continues":SLOT}"#.to_owned(),
            may_open: r#"{"may_open":SLOT}"#.to_owned(),
            schema_slot: "SLOT".to_owned(),
            bounded: None,
            budget_slot: String::new(),
            markers: Some((7, 8)),
            implicit_closer: vec![],
            boundary: None,
        };
        let admitted = |limits: &IngressLimits, prompt: Vec<i32>, schema: &str| {
            let params = SamplingParams {
                json_schema: Some(schema.to_owned()),
                ..Default::default()
            };
            let Some(Admitted::Run(admission)) = admit(request("r", prompt, params), limits) else {
                panic!("expected admission");
            };
            admission
        };
        let limits = IngressLimits {
            grammar: true,
            reasoning: Some(reasoning.clone()),
            ..limits()
        };
        let schema = r#"{"type":"object"}"#;

        // The prompt ends inside the block: the reply continues it.
        let opened = admitted(&limits, vec![1, 7, 3], schema);
        assert_eq!(opened.sampling_params.json_schema, None);
        assert_eq!(
            opened.sampling_params.structural_tag.as_deref(),
            Some(r#"{"continues":{"type":"object"}}"#)
        );
        assert_eq!(grammar_kind(&opened), Some("structural_tag"));
        // A block the prompt closed, or never opened: the reply may open one.
        for prompt in [vec![1, 7, 8, 3], vec![1, 2]] {
            assert_eq!(
                admitted(&limits, prompt, schema)
                    .sampling_params
                    .structural_tag
                    .as_deref(),
                Some(r#"{"may_open":{"type":"object"}}"#)
            );
        }
        // Without single-token markers every prompt counts as opening it.
        let unmarked = IngressLimits {
            reasoning: Some(ReasoningGrammar {
                markers: None,
                ..reasoning
            }),
            ..limits.clone()
        };
        assert_eq!(
            admitted(&unmarked, vec![1, 2], schema)
                .sampling_params
                .structural_tag
                .as_deref(),
            Some(r#"{"continues":{"type":"object"}}"#)
        );
        // A schema that is not JSON stays, for the compiler to refuse.
        let any = admitted(&limits, vec![1, 7], "$$ANY$$");
        assert_eq!(any.sampling_params.json_schema.as_deref(), Some("$$ANY$$"));
        assert_eq!(any.sampling_params.structural_tag, None);
        // Without a reasoning parser the schema constrains the whole reply.
        let plain = IngressLimits {
            reasoning: None,
            ..limits.clone()
        };
        assert_eq!(
            admitted(&plain, vec![1, 7], schema)
                .sampling_params
                .json_schema
                .as_deref(),
            Some(schema)
        );
    }

    #[test]
    fn a_json_answer_needs_a_prompt_that_ends_at_a_message_boundary() {
        // Block headers are 5 (model) 6 (text); 9 closes a message and 10 ends the turn.
        let limits = IngressLimits {
            grammar: true,
            reasoning: Some(ReasoningGrammar {
                continues: r#"{"continues":SLOT}"#.to_owned(),
                may_open: r#"{"may_open":SLOT}"#.to_owned(),
                schema_slot: "SLOT".to_owned(),
                bounded: None,
                budget_slot: String::new(),
                markers: None,
                implicit_closer: vec![],
                boundary: Some(MessageBoundary {
                    open_answer: vec![5, 6],
                    closed: vec![vec![9], vec![9, 10]],
                }),
            }),
            ..limits()
        };
        let schema = r#"{"type":"object"}"#;
        let admit_with = |prompt: Vec<i32>| {
            let params = SamplingParams {
                json_schema: Some(schema.to_owned()),
                ..Default::default()
            };
            admit(request("r", prompt, params), &limits).expect("one request id")
        };
        let tag = |admitted: Admitted| match admitted {
            Admitted::Run(admission) => admission.sampling_params.structural_tag,
            Admitted::Refused { .. } => panic!("expected admission"),
        };
        // An empty answer header: the reply is the payload.
        assert_eq!(
            tag(admit_with(vec![1, 9, 5, 6])).as_deref(),
            Some(r#"{"continues":{"type":"object"}}"#)
        );
        // A closed message, or no prompt: the reply writes its own blocks.
        for prompt in [vec![1, 9], vec![1, 9, 10], vec![]] {
            assert_eq!(
                tag(admit_with(prompt)).as_deref(),
                Some(r#"{"may_open":{"type":"object"}}"#)
            );
        }
        // A prompt that ends inside another block cannot take a JSON answer.
        for prompt in [vec![1, 9, 5], vec![1, 9, 5, 6, 2]] {
            let Admitted::Refused { state, .. } = admit_with(prompt) else {
                panic!("expected a refusal");
            };
            let message = state
                .finished_reason
                .as_ref()
                .and_then(FinishReason::abort_message)
                .expect("refused requests abort")
                .to_owned();
            assert!(
                message.contains("closed message or an empty assistant text header"),
                "{message}"
            );
        }
    }

    #[test]
    fn prompt_logprobs_bound_the_cached_prefix() {
        let limits = IngressLimits {
            enable_output_logprobs: true,
            ..limits()
        };
        let scored = TokenizedGenerateReqInput {
            return_logprob: true,
            logprob_start_len: 1,
            top_logprobs_num: 3,
            ..request(
                "a",
                vec![5, 6, 7, 8],
                SamplingParams {
                    max_new_tokens: Some(1),
                    ..Default::default()
                },
            )
        };
        let Some(Admitted::Run(admission)) = admit(scored, &limits) else {
            panic!("expected admission");
        };
        assert_eq!(admission.spec.max_cached_prefix_tokens, 1);
        let state = &admission.state;
        assert!(state.wants_input_logprobs());
        assert_eq!(state.input_logprob_rows.as_ref().map(Vec::len), Some(2));
        assert_eq!(state.input_top_logprob_rows.as_ref().map(Vec::len), Some(2));
        assert!(state.output_top_logprobs.is_some());

        // The default start scores only the last position: nothing to compute.
        let sampled_only = TokenizedGenerateReqInput {
            return_logprob: true,
            ..request("b", vec![5, 6, 7], SamplingParams::default())
        };
        let Some(Admitted::Run(admission)) = admit(sampled_only, &limits) else {
            panic!("expected admission");
        };
        assert_eq!(admission.spec.max_cached_prefix_tokens, i32::MAX);
        assert!(!admission.state.wants_input_logprobs());
        assert!(admission.state.returns_input_logprobs);
    }

    #[test]
    fn prompt_logprobs_accept_input_only_context() {
        let limits = IngressLimits {
            vocab_size: 64,
            enable_output_logprobs: true,
            ..limits()
        };
        for (input_ids, start) in [
            (vec![100, 10, 11, 12], 0),
            (vec![100, 100, 11, 12], 1),
            (vec![100, 100, 100, 12], 2),
            (vec![100, 100, 100, 100], 3),
        ] {
            let scored = TokenizedGenerateReqInput {
                return_logprob: true,
                logprob_start_len: start,
                ..request(
                    "input-only-context",
                    input_ids.clone(),
                    SamplingParams::default(),
                )
            };
            let Some(Admitted::Run(admission)) = admit(scored, &limits) else {
                panic!("unscored context must not be checked against the output vocabulary");
            };
            assert_eq!(admission.state.prompt_ids, input_ids);
            assert_eq!(
                admission.state.input_logprob_rows.as_ref().map(Vec::len),
                (start < 3).then_some((3 - start) as usize)
            );
        }
    }

    #[test]
    fn prompt_logprobs_refuse_targets_outside_the_output_vocabulary() {
        let limits = IngressLimits {
            vocab_size: 64,
            enable_output_logprobs: true,
            ..limits()
        };
        for start in 0..3 {
            for target_position in start + 1..4 {
                for target in [-1, 64, 100] {
                    let mut input_ids = vec![10; 4];
                    input_ids[target_position] = target;
                    let scored = TokenizedGenerateReqInput {
                        return_logprob: true,
                        logprob_start_len: start as i64,
                        ..request("invalid-target", input_ids, SamplingParams::default())
                    };
                    assert!(refused_message(admit(scored, &limits).unwrap())
                        .contains("inside the vocabulary"));
                }
            }
        }
    }

    #[test]
    fn binary_topk_admission_uses_the_normalizer_capability() {
        for (blockwise, stream) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut limits = limits();
            limits.enable_output_logprobs = true;
            limits.logprobs.full_vocab_top_k = 2;
            // Python owns the supported order names; ingress uses its verdict.
            limits.logprobs.logprob_order = "configured-blockwise-order".to_owned();
            limits.logprobs.blockwise_logprob_order = blockwise;
            let request = TokenizedGenerateReqInput {
                return_full_vocab_topk: true,
                return_logprob: true,
                top_logprobs_num: 2,
                stream,
                ..request("binary", vec![1, 2], SamplingParams::default())
            };
            let admitted = admit(request, &limits).unwrap();
            if blockwise {
                assert!(matches!(admitted, Admitted::Run(_)));
            } else {
                assert!(refused_message(admitted).contains("binary full-vocabulary top-k"));
            }
        }
    }

    #[test]
    fn logprobs_the_engine_cannot_return_are_refused() {
        let limits = IngressLimits {
            enable_output_logprobs: true,
            ..limits()
        };
        let top_k = |rid: &str, k: i64, max_new_tokens: i64| TokenizedGenerateReqInput {
            return_logprob: true,
            top_logprobs_num: k,
            ..request(
                rid,
                vec![1, 2],
                SamplingParams {
                    max_new_tokens: Some(max_new_tokens),
                    ..Default::default()
                },
            )
        };
        assert!(refused_message(admit(top_k("a", 21, 1), &limits).unwrap())
            .contains("between 1 and 20"));
        assert!(refused_message(admit(top_k("b", 2, 2), &limits).unwrap())
            .contains("max_new_tokens <= 1"));
        let disaggregated = IngressLimits {
            logprobs: LogprobServability {
                disaggregated: true,
                ..limits.logprobs.clone()
            },
            ..limits.clone()
        };
        assert!(
            refused_message(admit(top_k("c", 2, 1), &disaggregated).unwrap())
                .contains("disaggregated")
        );

        let prompt = |rid: &str, ids: Vec<i32>| TokenizedGenerateReqInput {
            return_logprob: true,
            logprob_start_len: 0,
            ..request(rid, ids, SamplingParams::default())
        };
        assert!(
            refused_message(admit(prompt("d", vec![1, 5000]), &limits).unwrap())
                .contains("inside the vocabulary")
        );
        // An id outside the vocabulary with both prompt ends inside it.
        assert!(
            refused_message(admit(prompt("d2", vec![1, 5000, 2]), &limits).unwrap())
                .contains("inside the vocabulary")
        );
        let narrowing = IngressLimits {
            logprobs: LogprobServability {
                supports_prompt_logprobs: false,
                ..limits.logprobs.clone()
            },
            ..limits.clone()
        };
        assert!(
            refused_message(admit(prompt("e", vec![1, 2]), &narrowing).unwrap())
                .contains("narrows its prefill rows")
        );
        // Layout-specific prompt chunk coordination belongs to the data plane.
        assert!(matches!(
            admit(prompt("f", vec![1, 2]), &limits).unwrap(),
            Admitted::Run(_)
        ));
    }

    #[test]
    fn token_ids_logprob_rows_are_checked_before_admission() {
        let limits = IngressLimits {
            enable_output_logprobs: true,
            ..limits()
        };
        // Four prompt tokens: a start at 1 scores two positions.
        let rows = |rid: &str, start: i64, rows: Vec<Vec<i32>>| TokenizedGenerateReqInput {
            return_logprob: true,
            logprob_start_len: start,
            token_ids_logprob_rows: Some(rows),
            ..request(rid, vec![5, 6, 7, 8], SamplingParams::default())
        };
        let state = |request| match admit(request, &limits) {
            Some(Admitted::Run(admission)) => admission.state,
            _ => panic!("expected admission"),
        };
        // Any ids in any order, repeats and empty lists included.
        let lists = vec![vec![7, 999, 7], vec![]];
        let admitted = state(rows("a", 1, lists.clone()));
        assert_eq!(admitted.token_ids_logprob_rows, Some(lists));
        assert_eq!(
            admitted.input_token_ids_logprob_rows,
            Some(vec![None, None])
        );
        // A start at the last position scores nothing and takes no list.
        let last = state(rows("b", 3, vec![]));
        assert_eq!(last.input_token_ids_logprob_rows, Some(vec![]));
        // Exactly the cap, counted with repeats.
        state(rows("c", 2, vec![vec![7; MAX_INPUT_TOKEN_IDS_LOGPROBS]]));

        let refused =
            |request, limits: &IngressLimits| refused_message(admit(request, limits).unwrap());
        assert_eq!(
            refused(rows("d", 1, vec![vec![7]]), &limits),
            "Invalid request: token_ids_logprob_rows must be 2 lists (len(input_ids) - \
             logprob_start_len - 1, with logprob_start_len >= 0) of token ids in [0, 1000)."
        );
        for request in [
            rows("e", 1, vec![vec![1000], vec![]]),
            rows("f", 1, vec![vec![], vec![-1]]),
        ] {
            assert!(refused(request, &limits).contains("token_ids_logprob_rows must be"));
        }
        // The default start, with no list or with one per prompt token.
        for lists in [vec![], vec![vec![7]; 4]] {
            assert_eq!(
                refused(rows("g", -1, lists), &limits),
                "Invalid request: token_ids_logprob_rows needs logprob_start_len >= 0."
            );
        }
        // One id over the cap, counted over the request's lists (the second
        // alone is at the cap), is refused on the list lengths before any id
        // is looked at.
        let over = vec![vec![5000], vec![7; MAX_INPUT_TOKEN_IDS_LOGPROBS]];
        assert_eq!(
            refused(rows("h", 1, over), &limits),
            "Invalid request: token_ids_logprob_rows asks for 4194305 token ids; at most \
             4194304 fit one request. Split the rows across requests."
        );
        let silent = TokenizedGenerateReqInput {
            return_logprob: false,
            ..rows("i", 1, vec![vec![7], vec![]])
        };
        assert!(
            refused(silent, &limits).ends_with("token_ids_logprob_rows needs return_logprob=true.")
        );
        // The layouts that cannot return top-k alternatives cannot return
        // these either.
        let base = &limits.logprobs;
        for (logprobs, reason) in [
            (
                LogprobServability {
                    logprob_order: "blockwise".to_owned(),
                    ..base.clone()
                },
                "token_ids_logprob_rows needs --logprob-order torch, not blockwise.",
            ),
            (
                LogprobServability {
                    pipeline_parallel: true,
                    ..base.clone()
                },
                "token_ids_logprob_rows is not supported with pipeline parallelism.",
            ),
            (
                LogprobServability {
                    disaggregated: true,
                    ..base.clone()
                },
                "token_ids_logprob_rows is not supported with disaggregated prefill and \
                 decode.",
            ),
        ] {
            let limits = IngressLimits {
                logprobs,
                ..limits.clone()
            };
            assert!(refused(rows("j", 1, vec![vec![7], vec![]]), &limits).ends_with(reason));
        }
    }

    #[test]
    fn sessions_and_requests_without_a_bootstrap_are_refused() {
        let session = TokenizedGenerateReqInput {
            session_params: Some(ts_wire::SessionParams {
                id: Some("s-1".to_owned()),
                ..Default::default()
            }),
            ..request("a", vec![1], SamplingParams::default())
        };
        assert!(refused_message(admit(session, &limits()).unwrap()).contains("session id s-1"));

        let disaggregated = IngressLimits {
            requires_bootstrap: true,
            ..limits()
        };
        let plain = request("b", vec![1], SamplingParams::default());
        assert!(refused_message(admit(plain, &disaggregated).unwrap()).contains("bootstrap"));
    }

    #[test]
    fn too_many_stop_tokens_are_a_client_error() {
        let many_stops = SamplingParams {
            stop_token_ids: Some((10..30).collect()),
            ..Default::default()
        };
        let Some(Admitted::Refused { state, .. }) =
            admit(request("a", vec![1], many_stops), &limits())
        else {
            panic!("expected a refusal");
        };
        let details = state.finished_reason.expect("finished").details();
        assert_eq!(
            details
                .0
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>(),
            ["type", "message", "err_type", "status_code"]
        );
        assert_eq!(details.0[3].1, Value::from(400));
    }

    #[test]
    fn a_stop_token_outside_the_vocabulary_is_a_client_error() {
        // 2^32 + 2 would otherwise narrow to token 2 and stop there.
        for id in [-1, 1000, (1 << 32) + 2] {
            let stop = SamplingParams {
                stop_token_ids: Some(vec![id]),
                ..Default::default()
            };
            let Some(Admitted::Refused { state, .. }) =
                admit(request("a", vec![1], stop), &limits())
            else {
                panic!("expected a refusal for {id}");
            };
            let details = state.finished_reason.expect("finished").details();
            assert_eq!(details.0[3].1, Value::from(400), "{id}");
        }
    }

    #[test]
    fn a_request_without_a_single_id_is_dropped() {
        let mut no_id = request("x", vec![1], SamplingParams::default());
        no_id.rid = None;
        assert!(admit(no_id, &limits()).is_none());
    }

    fn image(
        offsets: Vec<(i64, i64)>,
        handshake: Option<Vec<(&str, Value)>>,
    ) -> MultimodalDataItem {
        MultimodalDataItem {
            modality: Modality::Image,
            hash: None,
            pad_value: None,
            offsets: Some(offsets),
            feature: None,
            feature_shm: None,
            model_specific_data: ts_wire::Dict::default(),
            encoded: None,
            encoded_deepstack: None,
            encode_handshake: handshake.map(|fields| {
                ts_wire::Dict(
                    fields
                        .into_iter()
                        .map(|(key, value)| (Value::from(key), value))
                        .collect(),
                )
            }),
        }
    }

    fn with_images(items: Vec<MultimodalDataItem>) -> TokenizedGenerateReqInput {
        TokenizedGenerateReqInput {
            multimodal_inputs: Some(MultimodalInputs {
                mm_items: items,
                im_token_id: None,
                video_token_id: None,
                mrope_positions: None,
                mrope_position_delta: None,
                mrope_position_delta_scalar: None,
                mrope_position_delta_repeated_cache: None,
            }),
            ..request("r1", vec![0; 16], SamplingParams::default())
        }
    }

    #[test]
    fn request_media_classification_survives_payload_consumption() {
        let limits = IngressLimits {
            multimodal: true,
            ..limits()
        };
        use ts_metrics::RequestMedia;
        let img = image(vec![(0, 1)], None);
        let mut video = image(vec![(2, 3)], None);
        video.modality = ts_wire::Modality::Video;
        let mut mixed = img.clone();
        mixed.model_specific_data = ts_wire::Dict(vec![(
            "metric_has_video".to_owned(),
            ts_wire::Tensor {
                dtype: "int64".to_owned(),
                shape: vec![1],
                data: 1i64.to_le_bytes().to_vec().into(),
            },
        )]);
        for (items, expected) in [
            (vec![mixed], RequestMedia::Video),
            (vec![], RequestMedia::Text),
            (vec![img.clone()], RequestMedia::Multimodal),
            (vec![video.clone()], RequestMedia::Video),
            (vec![img.clone(), video.clone()], RequestMedia::Video),
            (vec![video, img], RequestMedia::Video),
        ] {
            let Some(Admitted::Run(admission)) = admit(with_images(items), &limits) else {
                panic!("expected admission");
            };
            assert_eq!(admission.state.metric_media, Some(expected));
        }
        let Some(Admitted::Run(admission)) = admit(
            request("text", vec![1, 2], SamplingParams::default()),
            &limits,
        ) else {
            panic!("expected admission");
        };
        assert_eq!(admission.state.metric_media, Some(RequestMedia::Text));
    }

    #[test]
    fn epd_items_name_their_encode_node_and_rows() {
        let limits = IngressLimits {
            multimodal: true,
            ..limits()
        };
        // A room past i64 (rooms are random 64-bit), two ranges of one
        // image, and an item the prefill node encodes itself.
        let room = (1u64 << 63) + 5;
        let request = with_images(vec![
            image(vec![(0, 1)], None),
            image(
                vec![(2, 4), (8, 9)],
                Some(vec![
                    ("bootstrap_host", Value::from("10.0.0.3")),
                    ("bootstrap_port", Value::from(8998)),
                    (
                        "bootstrap_room",
                        Value::Int(ts_wire::msgpack::Integer::Unsigned(room)),
                    ),
                ]),
            ),
        ]);
        let Some(Admitted::Run(admission)) = admit(request, &limits) else {
            panic!("expected admission");
        };
        assert_eq!(
            admission.embeddings,
            [EmbeddingItem {
                index: 1,
                host: "10.0.0.3".to_owned(),
                port: 8998,
                room,
                rows: 5,
            }]
        );
        // A token range whose row count overflows (or runs backwards) is
        // refused instead of wrapping.
        for offsets in [
            vec![(0, i64::MAX)],
            vec![(5, 3)],
            vec![(5, 4)],
            vec![(-1, 2)],
        ] {
            let request = with_images(vec![image(
                offsets,
                Some(vec![
                    ("bootstrap_host", Value::from("10.0.0.3")),
                    ("bootstrap_room", Value::from(7)),
                    ("bootstrap_port", Value::from(8998)),
                ]),
            )]);
            assert_eq!(
                refused_message(admit(request, &limits).expect("answered")),
                "Invalid request: item 0's token ranges are invalid or overflow their row count"
            );
        }
        // Items without a handshake take the same pad and scatter paths, so
        // their ranges are validated the same way.
        let request = with_images(vec![image(vec![(5, 4)], None)]);
        assert_eq!(
            refused_message(admit(request, &limits).expect("answered")),
            "Invalid request: item 0's token ranges are invalid or overflow their row count"
        );
        let request = with_images(vec![image(vec![(0, 16)], None)]);
        assert_eq!(
            refused_message(admit(request, &limits).expect("answered")),
            "Invalid request: item 0's token ranges are outside the prompt"
        );
        // A range past the prompt's tokens is refused: the embedder would
        // otherwise extend the prompt's token list.
        let request = with_images(vec![image(
            vec![(0, 16)],
            Some(vec![
                ("bootstrap_host", Value::from("10.0.0.3")),
                ("bootstrap_port", Value::from(8998)),
                ("bootstrap_room", Value::from(7)),
            ]),
        )]);
        assert_eq!(
            refused_message(admit(request, &limits).expect("answered")),
            "Invalid request: item 0's token ranges are outside the prompt"
        );
        // A handshake without its port cannot be received: refused.
        let request = with_images(vec![image(
            vec![(0, 1)],
            Some(vec![
                ("bootstrap_host", Value::from("10.0.0.3")),
                ("bootstrap_room", Value::from(7)),
            ]),
        )]);
        assert_eq!(
            refused_message(admit(request, &limits).expect("answered")),
            "Invalid request: item 0's encode handshake is malformed"
        );
    }

    const OPEN: i32 = 36;
    const CLOSE: i32 = 37;

    /// Markers `OPEN` and `CLOSE`, with placeholder tags.
    fn bounded_reasoning() -> ReasoningGrammar {
        ReasoningGrammar {
            continues: r#"{"continues":SLOT}"#.to_owned(),
            may_open: r#"{"may_open":SLOT}"#.to_owned(),
            schema_slot: "SLOT".to_owned(),
            bounded: Some(r#"{"bounded":BUDGET,"answer":SLOT}"#.to_owned()),
            budget_slot: "BUDGET".to_owned(),
            markers: Some((OPEN, CLOSE)),
            implicit_closer: vec![],
            boundary: None,
        }
    }

    fn budgeted() -> IngressLimits {
        IngressLimits {
            grammar: true,
            reasoning_usage: Some(bounded_reasoning()),
            ..limits()
        }
    }

    fn with_budget(budget: i64) -> SamplingParams {
        SamplingParams {
            thinking_budget: Some(budget),
            ..Default::default()
        }
    }

    fn budget_of(admission: &Admission) -> Option<(ThinkingBudgetTokens, u64)> {
        match &admission.constraint {
            Some(Constraint::ThinkingBudget { tokens, budget }) => Some((tokens.clone(), *budget)),
            _ => None,
        }
    }

    fn grammar_kind(admission: &Admission) -> Option<&'static str> {
        match &admission.constraint {
            Some(Constraint::Grammar(key)) => Some(key.kind),
            _ => None,
        }
    }

    fn admission(admitted: Admitted) -> Box<Admission> {
        match admitted {
            Admitted::Run(admission) => admission,
            Admitted::Refused { .. } => panic!("expected an admission"),
        }
    }

    #[test]
    fn a_budget_binds_only_a_prompt_that_ends_inside_an_open_block() {
        let limits = budgeted();
        let opened = request("a", vec![5, 6, OPEN], with_budget(100));
        let got = admission(admit(opened, &limits).unwrap());
        assert_eq!(
            budget_of(&got),
            Some((
                ThinkingBudgetTokens {
                    open: OPEN,
                    close: CLOSE,
                    implicit_close: vec![],
                },
                100
            ))
        );
        let zero = request("z", vec![5, OPEN], with_budget(0));
        assert_eq!(
            budget_of(&admission(admit(zero, &limits).unwrap())).map(|(_, budget)| budget),
            Some(0)
        );
        // Thinking off, or no block in the prompt.
        for prompt in [vec![5, OPEN, CLOSE, 7], vec![5, 6, 7]] {
            let plain = request("b", prompt, with_budget(100));
            assert_eq!(budget_of(&admission(admit(plain, &limits).unwrap())), None);
        }
        let none = request("c", vec![5, OPEN], SamplingParams::default());
        assert_eq!(budget_of(&admission(admit(none, &limits).unwrap())), None);
    }

    #[test]
    fn an_engine_without_budget_enforcement_leaves_the_request_alone() {
        let limits = limits();
        let carrying = request("a", vec![5, OPEN], with_budget(100));
        assert_eq!(
            budget_of(&admission(admit(carrying, &limits).unwrap())),
            None
        );
    }

    #[test]
    fn a_negative_budget_is_the_requests_error() {
        let with_schema = IngressLimits {
            reasoning: Some(bounded_reasoning()),
            ..budgeted()
        };
        for (limits, params) in [
            (limits(), with_budget(-1)),
            (budgeted(), with_budget(-1)),
            (with_schema, with_schema_budget(-1)),
        ] {
            let negative = request("n", vec![5, OPEN], params);
            assert_eq!(
                refused_message(admit(negative, &limits).unwrap()),
                "Invalid request: thinking_budget must be at least 0, got -1."
            );
        }
    }

    #[test]
    fn a_budget_with_regex_ebnf_or_a_structural_tag_on_an_open_block_is_refused_not_dropped() {
        let limits = budgeted();
        let grammars = [
            SamplingParams {
                regex: Some("[a-z]+".into()),
                ..with_budget(100)
            },
            SamplingParams {
                ebnf: Some(r#"root ::= "a""#.into()),
                ..with_budget(100)
            },
            SamplingParams {
                structural_tag: Some("{}".into()),
                ..with_budget(100)
            },
        ];
        for params in grammars {
            let opened = request("g", vec![5, OPEN], params.clone());
            assert!(refused_message(admit(opened, &limits).unwrap())
                .contains("cannot be combined with regex, ebnf or structural_tag"));
            let closed = request("h", vec![5, OPEN, CLOSE], params);
            assert!(grammar_kind(&admission(admit(closed, &limits).unwrap())).is_some());
        }
    }

    fn with_schema_budget(budget: i64) -> SamplingParams {
        with_schema(Some(budget))
    }

    fn with_schema(budget: Option<i64>) -> SamplingParams {
        SamplingParams {
            json_schema: Some(r#"{"type":"object"}"#.to_owned()),
            thinking_budget: budget,
            ..Default::default()
        }
    }

    #[test]
    fn a_budget_joins_the_json_schema_grammar_instead_of_a_matcher_of_its_own() {
        let limits = IngressLimits {
            reasoning: Some(bounded_reasoning()),
            ..budgeted()
        };
        let got =
            admission(admit(request("a", vec![5, OPEN], with_schema(Some(7))), &limits).unwrap());
        assert_eq!(
            got.sampling_params.structural_tag.as_deref(),
            Some(r#"{"bounded":7,"answer":{"type":"object"}}"#)
        );
        assert_eq!(got.sampling_params.json_schema, None);
        assert_eq!(grammar_kind(&got), Some("structural_tag"));
        let zero =
            admission(admit(request("z", vec![5, OPEN], with_schema(Some(0))), &limits).unwrap());
        assert_eq!(
            zero.sampling_params.structural_tag.as_deref(),
            Some(r#"{"bounded":0,"answer":{"type":"object"}}"#)
        );
        let huge = admission(
            admit(
                request("h", vec![5, OPEN], with_schema(Some(i64::MAX))),
                &limits,
            )
            .unwrap(),
        );
        assert_eq!(
            huge.sampling_params.structural_tag.as_deref(),
            Some(r#"{"bounded":2147483647,"answer":{"type":"object"}}"#)
        );
        // The budget slot is filled before the schema, which may contain its text.
        let tricky = SamplingParams {
            json_schema: Some(r#"{"const":"BUDGET"}"#.to_owned()),
            ..with_budget(3)
        };
        let tricky = admission(admit(request("t", vec![5, OPEN], tricky), &limits).unwrap());
        assert_eq!(
            tricky.sampling_params.structural_tag.as_deref(),
            Some(r#"{"bounded":3,"answer":{"const":"BUDGET"}}"#)
        );
    }

    #[test]
    fn a_json_schema_without_a_budget_or_on_a_closed_block_keeps_its_ordinary_tag() {
        let limits = IngressLimits {
            reasoning: Some(bounded_reasoning()),
            ..budgeted()
        };
        let tag = |prompt: Vec<i32>, budget: Option<i64>| {
            admission(admit(request("a", prompt, with_schema(budget)), &limits).unwrap())
                .sampling_params
                .structural_tag
        };
        let ordinary = |tag: &str| Some(format!(r#"{{"{tag}":{{"type":"object"}}}}"#));
        assert_eq!(tag(vec![5, OPEN], None), ordinary("continues"));
        assert_eq!(tag(vec![5, OPEN, CLOSE], Some(7)), ordinary("may_open"));
        assert_eq!(tag(vec![5], Some(7)), ordinary("may_open"));
    }

    #[test]
    fn a_budget_with_a_schema_that_cannot_wait_for_the_block_is_refused_not_dropped() {
        let limits = IngressLimits {
            reasoning: Some(bounded_reasoning()),
            ..budgeted()
        };
        for schema in ["$$ANY$$", "{not json"] {
            let params = SamplingParams {
                json_schema: Some(schema.to_owned()),
                ..with_budget(7)
            };
            let message =
                refused_message(admit(request("a", vec![5, OPEN], params), &limits).unwrap());
            assert!(
                message.contains("not with a json_object response"),
                "{message}"
            );
        }
    }

    #[test]
    fn a_budget_carries_the_parsers_implicit_closer() {
        let limits = IngressLimits {
            reasoning_usage: Some(ReasoningGrammar {
                implicit_closer: vec![9, 10],
                ..bounded_reasoning()
            }),
            ..budgeted()
        };
        let got = admission(admit(request("a", vec![5, OPEN], with_budget(3)), &limits).unwrap());
        assert_eq!(
            budget_of(&got).map(|(tokens, _)| tokens.implicit_close),
            Some(vec![9, 10])
        );
    }

    #[test]
    fn a_budget_with_a_schema_and_another_grammar_is_refused_not_swallowed_by_the_schema() {
        // The schema is rewritten into a structural tag; the budget must still be
        // judged against the fields as sent, or a regex would win and the budget
        // and the schema would vanish.
        let limits = IngressLimits {
            reasoning: Some(bounded_reasoning()),
            ..budgeted()
        };
        for budget in [0, 40] {
            let params = SamplingParams {
                regex: Some("[a-z]+".into()),
                ..with_schema(Some(budget))
            };
            let message =
                refused_message(admit(request("a", vec![5, OPEN], params), &limits).unwrap());
            assert!(
                message.contains("regex, ebnf or structural_tag"),
                "{message}"
            );
        }
    }

    #[test]
    fn a_prompt_that_already_left_the_block_through_the_implicit_closer_has_nothing_to_bound() {
        let limits = IngressLimits {
            reasoning_usage: Some(ReasoningGrammar {
                implicit_closer: vec![9, 10],
                ..bounded_reasoning()
            }),
            ..budgeted()
        };
        let bound = |prompt: Vec<i32>| {
            budget_of(&admission(
                admit(request("a", prompt, with_budget(3)), &limits).unwrap(),
            ))
        };
        assert!(bound(vec![5, OPEN, 6]).is_some());
        // The tool block's opener follows the opener; what comes after is the tool's.
        assert!(bound(vec![5, OPEN, 6, 9, 10, 7]).is_none());
        // Half of it is ordinary text.
        assert!(bound(vec![5, OPEN, 6, 9, 7]).is_some());
        // Reopened after the tool block.
        assert!(bound(vec![OPEN, 9, 10, OPEN, 8]).is_some());
    }

    #[test]
    fn an_engine_that_knows_no_block_markers_leaves_the_budget_alone() {
        for reasoning_usage in [
            None,
            Some(ReasoningGrammar {
                markers: None,
                bounded: None,
                ..bounded_reasoning()
            }),
        ] {
            let limits = IngressLimits {
                reasoning_usage,
                ..budgeted()
            };
            let carrying = request("a", vec![5, OPEN], with_budget(100));
            assert_eq!(
                budget_of(&admission(admit(carrying, &limits).unwrap())),
                None
            );
        }
    }

    #[test]
    fn a_budget_on_an_open_block_is_refused_when_grammar_constraints_are_off() {
        let limits = IngressLimits {
            grammar: false,
            ..budgeted()
        };
        let open = request("a", vec![5, OPEN], with_budget(100));
        let message = refused_message(admit(open, &limits).unwrap());
        assert!(message.contains("--grammar-backend xgrammar"), "{message}");
        let closed = request("b", vec![5, OPEN, CLOSE], with_budget(100));
        assert!(admit(closed, &limits).is_some_and(|got| matches!(got, Admitted::Run(_))));
    }
}
