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

//! The startup handshake (`engine/zmq_wire.py`).
//!
//! The frontend binds a ROUTER handshake socket, a ROUTER input socket and a
//! PULL output socket. Each engine (one per attention-DP rank) connects with
//! its two-byte little-endian engine index as its identity and:
//!
//! 1. sends HELLO ([`ReadyMessage`]) on the handshake socket;
//! 2. receives INIT ([`HandshakeInitMessage`]) with the input and output
//!    addresses;
//! 3. sends READY on the handshake socket;
//! 4. connects its input DEALER and registers on it with
//!    [`EngineCoreReadyResponse`];
//! 5. connects its output PUSH.
//!
//! These structs use the map layout, matching the frontend's named codec.

use crate::{
    codec::Dict,
    control::ControlReplySlim,
    frames::{REQUEST_ABORT, REQUEST_ADD, REQUEST_CONTROL, REQUEST_ENCODE},
    multimodal::{EncodeRequest, MultimodalDataItem, MultimodalInputs},
    output::BatchTokenIDOutSlim,
    request::{SessionParams, TokenizedGenerateReqInput},
    sampling::SamplingParams,
    value::Value,
};

/// HELLO status.
pub const STATUS_HELLO: &str = "HELLO";
/// READY status.
pub const STATUS_READY: &str = "READY";

wire_struct! {
    /// An INIT requesting admission for one encoder. Ordinary INIT maps
    /// contain the same addresses and omit the capability request.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct EncoderInit: map {
        /// Where to connect.
        pub addresses: HandshakeAddresses,
        /// Request tracked submissions and release receipts.
        pub encode_input_window_v1: bool = false,
    }
}

wire_struct! {
    /// Only returned to a frontend requesting encoder admission.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct EncoderReady: map {
        /// `READY`, like the ordinary handshake status.
        pub status: String,
        /// Absent on an engine that did not confirm the protocol.
        pub encode_input_window_v1: Option<EncoderCapacity> = None,
    }
}

wire_struct! {
    /// Pending inputs a single encoder can hold across all TP ranks.
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub struct EncoderCapacity: map {
        /// Media items.
        pub items: u64,
        /// Request frames and any shared tensor storage.
        pub bytes: u64,
    }
}

wire_struct! {
    /// Engine to frontend handshake status (HELLO or READY).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyMessage: map + Default {
        /// `HELLO` or `READY`.
        pub status: Option<String> = None,
        /// The engine runs on the frontend's host.
        pub local: Option<bool> = None,
        /// The engine runs without an in-process frontend.
        pub headless: Option<bool> = None,
        /// Hash of the engine's parallel configuration.
        pub parallel_config_hash: Option<String> = None,
        /// How many engines dial the frontend as one group (one per
        /// attention-DP rank; an EPD encode server dials alone), so a
        /// frontend not told the count awaits them all.
        pub engine_count: Option<i64> = None,
    }
}

wire_struct! {
    /// Frontend-owned socket addresses sent in INIT.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct HandshakeAddresses: map + Default {
        /// Input ROUTER addresses; engines use the first.
        pub inputs: Vec<String> = Vec::new(),
        /// Output PULL addresses; engines use the first.
        pub outputs: Vec<String> = Vec::new(),
        /// DP coordinator input, unused by TokenSpeed.
        pub coordinator_input: Option<String> = None,
        /// DP coordinator output, unused by TokenSpeed.
        pub coordinator_output: Option<String> = None,
        /// Frontend stats publisher, unused by TokenSpeed.
        pub frontend_stats_publish_address: Option<String> = None,
    }
}

wire_struct! {
    /// Frontend to engine INIT, the reply to HELLO.
    #[derive(Debug, Clone, PartialEq)]
    pub struct HandshakeInitMessage: map {
        /// Where to connect.
        pub addresses: HandshakeAddresses,
        /// Opaque to the engine.
        pub parallel_config: Dict<Value, Value> = Dict::default(),
    }
}

wire_struct! {
    /// The engine's configuration, sent when it registers on the input socket.
    ///
    /// Field names, not order, are the contract; some names are the
    /// frontend's vocabulary rather than TokenSpeed's.
    #[derive(Debug, Clone, PartialEq)]
    pub struct EngineCoreReadyResponse: map + Default {
        /// Longest supported sequence.
        pub max_model_len: i64 = 0,
        /// KV pages on the device.
        pub num_gpu_blocks: i64 = 0,
        /// Prefix-cache matching granularity in tokens.
        pub prefix_granularity: i64 = 0,
        /// DP stats address, unused by TokenSpeed.
        pub dp_stats_address: Option<String> = None,
        /// Model dtype: `bfloat16`, `float16` or `float32`.
        pub dtype: String = "bfloat16".to_owned(),
        /// Multimodal encoder dtype, if any.
        pub multimodal_encoder_dtype: Option<String> = None,
        /// `tokenspeed-<version>`; the frontend's field name.
        pub vllm_version: String = String::new(),
        /// Ranks in the engine.
        pub world_size: i64 = 1,
        /// Attention-DP ranks.
        pub data_parallel_size: i64 = 1,
        /// Attention-TP ranks.
        pub tensor_parallel_size: i64 = 1,
        /// Pipeline stages.
        pub pipeline_parallel_size: i64 = 1,
        /// KV parallelism (`--kv-parallel-size`); the frontend's field name.
        pub decode_context_parallel_size: i64 = 1,
        /// This engine's attention-DP rank.
        pub data_parallel_rank: i64 = 0,
        /// Running-request limit.
        pub max_num_seqs: i64 = 0,
        /// Tokens per step limit; `0` is no cap.
        pub max_num_batched_tokens: i64 = 0,
        /// Served model name.
        pub instance_id: String = String::new(),
        /// KV cache capacity in tokens.
        pub kv_cache_size_tokens: Option<i64> = None,
        /// KV cache capacity in maximum-length requests.
        pub kv_cache_max_concurrency: Option<f64> = None,
        /// KV event publisher configuration.
        pub kv_events_config: Option<Dict<Value, Value>> = None,
        /// The request types the engine takes ([`REQUEST_ADD`], ...); none
        /// listed means add and abort.
        pub request_types: Vec<String> = Vec::new(),
        /// The field order of each positional struct the engine decodes or
        /// emits, by struct name (a tag is not a field): a frontend finds
        /// the optional output columns by name and checks the request
        /// layouts it encodes against these.
        pub positional_layouts: Dict<String, Vec<String>> = Dict::default(),
        /// The engine's role: `null`, `prefill`, `decode` or `encode`.
        pub disaggregation_mode: Option<String> = None,
        /// Where a prefill or encode engine's bootstrap server listens: the
        /// rendezvous a frontend puts on the requests it routes there.
        pub bootstrap_host: Option<String> = None,
        /// See `bootstrap_host`.
        pub bootstrap_port: Option<i64> = None,
        /// The checkpoint's `model_type`.
        pub model_type: Option<String> = None,
        /// The checkpoint's `architectures`.
        pub architectures: Vec<String> = Vec::new(),
        /// Whether the language model's rotary positions are MRoPE (its
        /// rope config names an `mrope_section` or an `mrope` type); `None`
        /// when it has no rope config. A frontend that sends multimodal
        /// items computes their MRoPE positions from this and the three
        /// layout facts below.
        pub mrope_positions: Option<bool> = None,
        /// The vision tower's `spatial_merge_size`.
        pub spatial_merge_size: Option<i64> = None,
        /// The image placeholder token id.
        pub image_token_id: Option<i64> = None,
        /// The video placeholder token id.
        pub video_token_id: Option<i64> = None,
        /// Effective target output vocabulary, after revision/config overrides.
        /// Absent for encoders and older engine registrations.
        pub output_vocab_size: Option<i64> = None,
        /// A local sender may publish image tensors using the claim protocol
        /// in [`crate::multimodal::IMAGE_SHM_PREFIX`]. Older hosts omit this.
        pub image_shm_claim: bool = false,
        /// With peer prefix sharing, the name a request's `peer_holder`
        /// gives this engine: `host:port`, or `host:port/r` for
        /// attention-DP rank `r > 0`.
        pub peer_prefix_endpoint: Option<String> = None,
        /// The hex digest of the cache identity the engine started with
        /// (never re-registered on live weight updates). While both engines
        /// serve their startup weights, a prefill or fused engine reads only
        /// from an engine whose digest equals its own. Without
        /// `--enable-memory-saver`, a live weight update that keeps
        /// `weight_version` (`flush_cache=false`, or `flush_cache=true` with
        /// the same version) leaves the startup identity active so equal
        /// startup digests still match across changed weights, while a flushed
        /// update that changes `weight_version` disables peer admission until
        /// restart. Only `--enable-memory-saver` installs a new live identity
        /// without restarting.
        pub peer_prefix_identity: Option<String> = None,
    }
}

impl EngineCoreReadyResponse {
    /// Whether the engine takes requests of type `kind`; one that lists none
    /// takes add and abort.
    pub fn takes(&self, kind: &str) -> bool {
        if self.request_types.is_empty() {
            return kind == REQUEST_ADD || kind == REQUEST_ABORT;
        }
        self.request_types.iter().any(|listed| listed == kind)
    }

    /// Declare a scheduler engine's request types and positional layouts.
    pub fn declare_scheduler(&mut self) {
        self.request_types = [REQUEST_ADD, REQUEST_ABORT, REQUEST_CONTROL]
            .map(str::to_owned)
            .to_vec();
        self.positional_layouts = layouts(&[
            (
                "TokenizedGenerateReqInput",
                TokenizedGenerateReqInput::FIELDS,
            ),
            ("SamplingParams", SamplingParams::FIELDS),
            ("SessionParams", SessionParams::FIELDS),
            ("MultimodalInputs", MultimodalInputs::FIELDS),
            ("MultimodalDataItem", MultimodalDataItem::FIELDS),
            ("BatchTokenIDOutSlim", BatchTokenIDOutSlim::FIELDS),
            ("ControlReplySlim", ControlReplySlim::FIELDS),
        ]);
    }

    /// Declare an EPD encode server's request types and positional layouts.
    pub fn declare_encoder(&mut self) {
        self.request_types = vec![REQUEST_ENCODE.to_owned()];
        self.positional_layouts = layouts(&[
            ("EncodeRequest", EncodeRequest::FIELDS),
            ("MultimodalDataItem", MultimodalDataItem::FIELDS),
        ]);
    }
}

fn layouts(structs: &[(&str, &[&str])]) -> Dict<String, Vec<String>> {
    Dict(
        structs
            .iter()
            .map(|(name, fields)| {
                (
                    (*name).to_owned(),
                    fields.iter().map(|field| (*field).to_owned()).collect(),
                )
            })
            .collect(),
    )
}
