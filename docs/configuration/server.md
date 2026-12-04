# Server parameters

This page documents the parameters operators usually set directly. TokenSpeed
uses familiar serving parameter names where the semantics match and keeps
TokenSpeed-specific knobs for runtime features with different meaning.

For a compact compatibility table, see
[Compatible parameters](./compatible-parameters.md).

## Model loading

| Parameter | Purpose |
| --- | --- |
| positional `model` | Model path or Hugging Face repo ID. |
| `--model` | Equivalent to positional `model`. |
| `--tokenizer` | Tokenizer path when it differs from the model path. |
| `--tokenizer-mode` | Select tokenizer behavior. `auto` uses fast tokenizers and model-specific hooks when available. |
| `--load-format` | Weight loading format: `auto`, `pt`, `safetensors`, `runai_streamer`, `npcache`, `dummy`, or `extensible`. `runai_streamer` requires `runai-model-streamer>=0.16.1` and streams safetensors from local paths or object-store URIs (`gs://`, `s3://`). |
| `--model-loader-extra-config` | Optional JSON object of loader-specific options. For `runai_streamer` (requires `runai-model-streamer>=0.16.1`, or `pip install "tokenspeed[runai]"`): `concurrency` (positive int), `memory_limit` (non-negative int bytes), `distributed` (bool), and `distributed_scope` (`"local"` or `"global"`, required when `distributed` is `true` and rejected when `false`). `"local"` sets `RUNAI_STREAMER_DIST_GLOBAL=0` (broadcast within each node); `"global"` sets `RUNAI_STREAMER_DIST_GLOBAL=1` (shard reads and broadcast across all hosts in the default NCCL process group). Distributed streaming requires CUDA and a multi-rank process group with NCCL serving CUDA, pins `RUNAI_STREAMER_DIST=1`, and streams through `cuda:<rank>` (subject to `runai-model-streamer`'s internal `2 * max_chunk` free-VRAM check). Yielded tensors are copied out of streamer staging buffers to standalone CPU storage in both distributed and non-distributed modes. |
| `--trust-remote-code` | Allow custom model code from the model repository. `ts serve` forwards this flag to SMG when enabled, allowing its Python chat renderer fallback. Disabled by default on the CLI. |
| `--revision` | Model branch, tag, or commit. |
| `--download-dir` | Hugging Face download/cache directory. |
| `--hf-overrides` | JSON overrides for model configuration values. |

When constructing `ServerArgs` or `ModelConfig` in Python, remote code is
disabled by default. Pass `trust_remote_code=True` to allow custom code from
the model repository.

Safetensors checkpoints only need read permission. The loader does not create
shared writable mappings of source shards. Models that need shared writable
host storage must own separate working storage.

### Checkpoint prefetch and TP shards

Safetensors loading prefetches checkpoints into the OS page cache. Ranks on
the same node divide background reads in sorted shard order. Every node
prefetches its own copy. Each reader keeps the full consumption order within
the existing window of min(40 GiB, 25% of available host memory), including
shards assigned to peers. Reads remain asynchronous: a consumer does not
wait for another rank and can demand-page an unfinished peer shard. Models
with rank-dependent weight-name filters prefetch independently. Use
`--disable-weight-loader-prefetch-checkpoints` to disable prefetch or
`--weight-loader-prefetch-num-threads` to set reader concurrency per rank.

The programmatic `LoadConfig(load_format="sharded_state")` loader reads only
the current global rank's files,
named `model-rank-{rank}-part-{part}.safetensors` by default. These are
post-processed runtime state dictionaries, not ordinary Hugging Face shards.
Reload with the same model configuration, parallel mapping, quantization,
and runtime weight layout. The loader constructs and post-processes the
model before copying the saved state into it. Check compatibility for the
model and quantization in use. Keep model configuration/tokenizer
files with the checkpoint. Pass a custom filename pattern through
`LoadConfig.model_loader_extra_config`, for example
`{"pattern": "model-rank-{rank}-part-{part}.safetensors"}`. The serving CLI does
not expose this loader or its extra configuration.

## Plugin server arguments

Installed plugins may register typed options for the flat `--extra-server-args`
JSON object, for example `--extra-server-args '{"extension_tile_size":64}'` when
a plugin owns that field. This is the only CLI entry for plugin options;
registration does not add per-field flags. Python callers pass the same dictionary through
`ServerArgs(extra_server_args=...)`. Unknown fields, invalid values and duplicate
field registrations are rejected. HF overrides remain for model definitions.
See [plugin server arguments](../design/plugin-server-args.md) for registration
and model-construction contracts.

## Sparse KV offloading

`--kv-offload-config` accepts a JSON object with four required fields:
`layers` (unique target attention layer IDs), `hot_tokens` (a positive power of
two), `host_gb` (a finite positive budget in GiB), and `overlap` (an explicit
boolean enabling cross-layer prefetch). Omitting the argument disables offload.
The model cache recipe validates supported fields, selection capacity, and
execution constraints; unsupported recipes reject the configuration.

Plugin execution options use `--extra-server-args`, a flat JSON object whose
fields are registered and validated by the owning plugin. For a plugin supporting
a window ring, set `kv_offload_window_ring` there explicitly. Do not put
`window_ring` in the offload object or use the legacy `hf_overrides.kv_offload`
entry; both are rejected. This option does not enable MTP, CUDA Graph, scheduler
overlap, or change numerical settings implicitly.

Offloading uses capacity aborts instead of snapshot recovery. Its snapshot
pool is disabled automatically; positive snapshot sizes, snapshot request
caps, and `--debug-force-retraction-interval` are rejected. Under decode
memory pressure the scheduler releases the victim's history blocks and
request slot and reports `CapacityAbort` to the client. A client that wants
to continue must submit a new request. The fixed hot allocation persists;
its request partition is invalidated before another PD owner uses it.

## Precision and quantization

| Parameter | Purpose |
| --- | --- |
| `--dtype` | Model weight and activation dtype. `auto` follows model metadata. |
| `--kv-cache-dtype` | KV cache dtype. Lower precision reduces KV memory. `nvfp4` stores packed E2M1 payloads with one E4M3 scale per 16 `head_dim` elements (no global scale) for Qwen4-Exp QSA attention. FlatKV stores scales inline by default. `--no-qwen4-exp-flat-kv` uses separate scale planes. Prefill, decode and verify use FlashInfer PrimTS on SM100/SM103 for 256-wide heads and compatible logical top-k metadata, and FlashInfer's default `qsa_sparse_paged_attention` on SM90 for inline-scale 256-wide FlatKV when `flashinfer.sparse` exposes it. Other FP4 QSA calls use Triton. The indexer's compressed keys stay BF16. FP4 KV and `--decode-monokernel` are incompatible. |
| `--kv-cache-quant-method` | KV cache quantization method. |
| `--mamba-ssm-dtype` | Stored linear-attention recurrent state dtype (GDN and KDA): `float32` (default) or `bfloat16`. Scans still accumulate in FP32; `bfloat16` halves state memory. |
| `--enable-deferred-gdn-state` | Defer accepted recurrent replay to the next GDN layer's WY state read. Off by default. NVIDIA BF16 state, K128/V128 chain MTP3/T4 with value-head counts divisible by four and one pipeline stage; convolution commits immediately. Stopped rows and distinct source/destination state blocks commit immediately; unsupported forwards first materialize pending rows. Reserves a second batch payload bank (about 291 MiB at batch 128 and 36 GDN layers) plus small slot metadata. See [the execution contract](../design/unified_path.md#deferred-gdn-accepted-state). |
| `--quantization` | Weight quantization mode such as `fp8`, `nvfp4`, `w8a8_fp8`, or `compressed-tensors`. |
| `--quantization-param-path` | JSON file of FP8 KV cache scaling factors, read only under an FP8 KV cache. KV caches run unscaled, so every factor must be 1.0, as must any KV-cache scale the checkpoint carries. |
| `--enable-fp8-attn-proj` | Enable online FP8 QKV/O and GDN QKVZ/output projections in the Qwen3.5 or Qwen4-Exp target model. Off by default. |
| `--prefill-collective-payload {bf16,int8-block16}` | Muse Spark: the payload encoding of the owned-row prefill collectives (the QKVG all-to-all and the attention and expert reduce-scatters) in extend forwards. `bf16` (the default) transfers the rows as produced; `int8-block16` transfers INT8 codes with an FP32 scale per 16 elements (a payload of 1.25 bytes an element) and decodes them to BF16 before the collective's arithmetic. A numerics change; decode and verify forwards stay BF16, and with `--owned-attention-output all-to-all` the attention heads travel as BF16. Refused for other checkpoints, under `--numerics rl-bitwise`, and at startup when the server prepares no Iris owned-row layout for it (Iris needs gfx950 and attention TP 4 or 8; the layout needs forwards large enough for its row boundary). |
| `--owned-attention-output {reduce-scatter,all-to-all}` | Muse Spark: how owned-row prefill (extend) forwards return attention outputs to the token owners. `reduce-scatter` (the default) reduce-scatters every rank's partial projection; `all-to-all` sends each owner its rows of every rank's heads and projects them through the whole output projection, gathered on every rank after loading: 128 MiB (8192 × 8192 BF16) a layer, about 7.75 GiB a rank over 62 layers, taken from the KV pool. Fewer bytes; a numerics change. Decode forwards keep the reduce-scatter. Refused for other checkpoints, under `--numerics rl-bitwise`, and at startup when the server prepares no Iris owned-row layout for it (Iris needs gfx950 and attention TP 4 or 8; the layout needs forwards large enough for its row boundary); live weight updates are refused with `all-to-all`. |

### Qwen FP8 attention projections

Online conversion applies to floating target projection weights. It preserves
existing FP8 configs and per-projection formats in mixed checkpoints. MTP draft
projections follow the checkpoint.

Group128 quantizes floating weights once after loading with 128×128 block
scales and dynamically quantizes activation rows in groups of 128 channels.
The GEMM returns the model's floating activation dtype. On SM100/SM103,
`--dense-gemm-backend deepgemm` prepares UE8M0 weight scales and writes
activation scales directly into the packed layout. The `auto` backend uses
FP32 scales for this online block FP8 path.

For an NVFP4 checkpoint with floating attention projections, use

```bash
--quantization nvfp4 --enable-fp8-attn-proj
```

Target models resolve the projection switch once and pass it to their layers.
MTP backbones explicitly disable additional online FP8 projection quantization
and retain their checkpoint quantization policy.

GDN splits its input into an FP8 QKVZ GEMM and a floating BA GEMM. Any split
QKVZ/BA projection uses BA overlap when an auxiliary stream is available,
regardless of quantization format. The streams join before the attention boundary.
The standard FP8 exclusions cover BA, convolution, and Mamba mixer
projections. Explicit checkpoint exclusions also apply.
With the switch off, floating GDN checkpoint projections stay floating even
with a global online FP8 config. Serialized GDN projections use the
checkpoint config.

#### Projection fusion

With packed DeepGEMM scales, eligible BF16 output projections fuse activation
quantization with the full-attention sigmoid gate or GDN per-head RMSNorm and
SiLU/sigmoid gate. This path preserves the BF16 rounding boundary and supports
group128, CUDA Graph and PDL. Fusion requires a power-of-two head width of at
least 128 and BF16 norm weights for GDN. Other supported projection layouts
apply the gate or norm before a separate quantization launch.

## Numerics

`--numerics` names the numerical contract a deployment promises. The design
and the per-model verification gate are in `docs/design/numerics.md`. Every
switch an envelope folds is also available individually under `auto`.

| Parameter | Purpose |
| --- | --- |
| `--numerics {auto,rl-bitwise}` | `auto` uses each option's default. `rl-bitwise` folds the determinism switches (`--batch-invariant-collectives`, `--disable-autotune`, `--disable-tf32`, `--disable-pdl`, no fused all-reduce, batch-invariant MoE planning, `--sampling-stream per-request`, `--dsa-slot-order selection`) so tokens and logprobs are bitwise identical across runs and batch compositions, and the trainer-operation-order switches below so a teacher-forced pass reproduces the RL trainer's logprobs. Needs MoE TP 1 and a vocabulary that is a multiple of 32768; a model serves it only once its profile lists it. |
| `--disable-autotune` | Disable startup FlashInfer tactic profiling. Matching caches still load; CuTe warmup continues except under pipeline parallelism. PrimTS skips extra group enumeration. |
| `--enable-startup-requests` | Before reporting ready, the engine serves a few requests of its own through the ordinary serving path: one one-token request, one each of a thirty-second of a prefill chunk, a sixteenth, one token more, and three sixteenths, one of a full chunk, then a full batch, sized from the server's limits. The first client requests then compile nothing that path reaches. Not supported with `--disaggregation-mode`, `--kvstore-storage-backend` or `--shared-l2-config`. See [Startup requests](../design/event-loop.md#startup-requests). |
| `--batch-invariant-collectives` | One association order per reduction, independent of the batch: every reduction runs as NCCL data movement plus a fixed-rank-order fp32 fold (an all-reduce costs world_size x the traffic); gathers keep the multicast kernels. Folded in by `rl-bitwise`. |
| `--force-deterministic-rsag` | NCCL and the fold only: no symmetric-memory path (multicast gathers, the trtllm/Triton all-reduce tiers, distributed argmax). Not folded in by `rl-bitwise`, under which it only moves the gathers to NCCL. |
| `--sampling-stream {batch,per-request}` | `per-request` draws every non-greedy row from a stream keyed by the request's seed and position only, so a request samples the same tokens alone and inside any batch. Folded in by `rl-bitwise`. |
| `--yarn-ramp-mask-device {cuda,cpu}` | Device that computes the `deepseek_yarn` linear ramp mask. Defaults to `cuda`, independently of the frequency device. Folded to `cpu` by `rl-bitwise`. |
| `--yarn-frequency-device {cuda,cpu}` | Device that computes YaRN powers, divisions and interpolation. Defaults to `cuda`, independently of the ramp device. Folded to `cuda` by `rl-bitwise`, overriding an explicit `cpu`; paired with its CPU ramp. |
| `--mla-lora-scale {folded,runtime}` | Where LongCat-style MLA applies its `sqrt(hidden / lora_rank)` norm scales: folded into the norm weights at load, or multiplied at runtime after `q_b_proj` / `kv_a_layernorm` as the trainer does. Folded to `runtime` by `rl-bitwise`. |
| `--layer-boundary-norm {fused,unfused}` | `unfused` materializes `hidden + residual` in bf16 before the norm that opens each physical layer and before the final norm, instead of the fused add+norm kernel; also vetoes all-reduce+norm fusion. Folded to `unfused` by `rl-bitwise`. |
| `--router-topk {fused,torch}` | Correction-bias MoE routing: the fused CUDA kernel, or fp32 `torch.softmax` + `torch.topk(probs + bias)` with PyTorch tie order and `-1` zero-expert ids. Folded to `torch` by `rl-bitwise`. |
| `--logprob-order {torch,blockwise,blockwise-direct,blockwise-16384,blockwise-direct-16384}` | Order of the selected-token log-softmax: `torch.log_softmax`, or fixed-width blockwise reduction over 32768-wide vocab blocks; output and prompt (input) logprobs share it. `blockwise` returns negative cross-entropy; `blockwise-direct` uses direct subtraction. The `-16384` variants select 16384-wide blocks independently of serving TP. Changes logprobs only. `rl-bitwise` folds to `blockwise`, overriding explicit `torch` and preserving an explicit blockwise form and block width. |
| `--dsa-slot-order {selection,sorted}` | The order a token's selected KV rows are reduced in by the sparse (DSA) attention: as the top-k leaf emitted them (`selection`), or in ascending position order (`sorted`: one reduction order per selected set, invariant across batch compositions, runs and engines -- not ascending slot order, which follows the page placement). The top-k leaf emits the order and the core keeps it, so both must declare the `slot_order` trait (registered batch-invariant leaves); a silent kernel is refused under `sorted`. Defaults to `selection`; `rl-bitwise` fixes it to `selection`, overriding an explicit `sorted`. Both top-k and attention leaves must still be batch-invariant under `rl-bitwise`. |
| `--moe-combine-order {rank,slot}` | How a token's routed-expert contributions meet across the MoE TP-EP group. `rank`: the MoE kernel returns this rank's partial and the host sums the partials, adding LongCat's identity zero-expert residual once around the reduction. `slot`: the MoE kernel folds the token's top-k slots in fp32 slot order across the EP group itself, residual included, as the trainer's grouped MLP does, and the host reduces nothing; needs MoE TP 1 and a kernel declaring `combine_order` with `slot` (a registered batch-invariant leaf), and vetoes all-reduce+norm fusion. Folded to `slot` by `rl-bitwise`. |

## API surface

| Parameter | Purpose |
| --- | --- |
| `--host` | HTTP bind host. |
| `--port` | HTTP bind port. |
| `--served-model-name` | The model's name in metric labels. Under `ts serve`, requests may also name the model by it; the OpenAI-compatible API lists the model path. |
| `--api-key` | SMG gateway API key for authorization with upstream workers. |
| `--chat-template` | Built-in chat template name or template file path (handled by the smg gateway). |
| `--stream-interval` | Streaming buffer size in generated tokens. The server streams the first step's tokens at once, then whenever at least this many tokens are unsent. Smaller values stream more often. |
| `--weight-version` | Initial model-weight version, the L3 cache's namespace (see [Weight versions](#weight-versions)). Defaults to `default`. |
| `--model-update-config` | JSON object handed to the Model Updater SDK for the Mooncake weight update. Requires the three flags below; see [Mooncake weight updates](#mooncake-weight-updates). |
| `--model-update-sdk-module` | Import path of the Model Updater SDK module. Imported in the scheduler process on the first Mooncake update, not at startup. Required with `--model-update-config`. |
| `--model-update-engine-type` | SDK `EngineType` member name for this engine, resolved as `EngineType[value.upper()]`. Required with `--model-update-config`. |
| `--model-update-draft-weights` | `retain` or `refresh`: whether a Mooncake update also streams the speculative draft model's weights. Required with `--model-update-config`. |

### Weight versions

The weight loads (see [RL weight updates](#rl-weight-updates)) take an
optional `weight_version`. With L3 storage on, it names the namespace that new
pages publish under (`--weight-version` names the first one), and it changes
only after the load succeeds on every rank. A new `weight_version` requires
`flush_cache=True`, and a flushed load must name its version, so independent
checkpoints cannot share a namespace. Intermediate loads pass `None` to keep
the current one until the last load flushes. Without L3 storage the engine
keeps no version.

### NPU top-p sampling

The HF model config boolean `npu_sampling_top_p_top_k_cap` is **false by
default**. Enable NPU sampling candidate truncation at startup with:

```bash
--hf-overrides '{"npu_sampling_top_p_top_k_cap": true}'
```

On `ascend_full`, a request with `top_p < 1` and omitted `top_k` (or
`top_k=-1`) then uses an effective `top_k=4096`: select the top 4096
candidates, normalize their probabilities, then apply top-p filtering.
This limits the candidate set and can change the distribution compared
with whole-vocabulary top-p sampling. Set the field to `false` for
whole-vocabulary top-p; the override affects the loaded configuration,
without editing the checkpoint's `config.json`.

The option does not affect GPU sampling backends, `top_p=1`, greedy
requests, or explicit finite top-k values. Existing `ascend_full` behavior
still caps explicit finite top-k above 4096 at 4096. The same per-request
policy applies in eager execution, graph replay and chain verification.

### Logprobs

| Parameter | Purpose |
| --- | --- |
| `--enable-output-logprobs` | Gate for every logprob request. Off by default; the sampler gathers logprobs only when on, and a request asking for them on a server without the flag is rejected. |
| `--full-vocab-top-k K` | Enable fixed-width binary head/tail scoring for requests with `return_full_vocab_topk=true`; 0 disables it. Requires output logprobs, a blockwise logprob order, and request `top_logprobs_num=K` (1–128). See [binary output](../design/full-vocabulary-output.md). |
| `--full-vocab-top-k-solution SOLUTION` | Explicit block-sum-exp provider for binary full-vocabulary scoring; required when K is nonzero. Choose the provider matching the deployment's numerical contract. |
| `--input-logprob-chunk-tokens` | Prompt rows pushed through the LM head per chunk when a request asks for prompt (input) logprobs. Defaults to `256`. A sizing knob only: the transient per-chunk cost is about `chunk × vocab × (2 + 2 + 4)` bytes (the bf16 logits shard, the bf16 TP-gathered logits, the fp32 log-softmax), so the default costs about 256 MiB at a 128K vocabulary, and the value never changes a result (log-softmax is row-local). |

A request asks for logprobs with `return_logprob`. Its output frames carry
the sampled tokens' logprobs with their ids (`output_token_logprobs_val` and
`_idx`) and, with `logprob_start_len`, prompt (input) logprobs
(`input_token_logprobs_val` and `_idx`):

- `logprob_start_len=-1` (the default) returns the single entry
  `(null, input_ids[-1])` and computes nothing extra.
- `logprob_start_len=s` with `0 <= s < len(input_ids)` returns
  `len(input_ids) - s` entries: `(null, input_ids[s])` first, then the
  logprob of each following prompt token given its prefix. `s >= len(input_ids)`
  is a 400.

`ts serve`'s gateway (SMG's direct lane) carries the sampled tokens'
logprobs, the prompt logprobs and the top candidates the engine computes;
which of its routes renders them is the gateway's (`/generate` returns the
prompt logprobs, chat completions the candidates).

The engine computes prompt logprobs with the same fp32 log-softmax as the
output logprobs (see `docs/design/numerics.md`), accumulates them across
chunked-prefill chunks, and ships them once, on the first frame after the
prompt finished. A request that returns them from position `s` skips the
prefix cache for positions `>= s`, so the engine recomputes those positions
and always has logits for them. Positions before `s` reuse the cache as
usual. Mixed prefill/decode batches (`--enable-mixed-batch`) are supported
where the selected parallelism configuration permits them.
A NaN or infinite prompt logprob terminates the request with a
`NumericalError` exactly like NaN logits on a sampled token
(`--enable-nan-detection`). The response never carries a non-finite value.

The ingress refuses with a 400 any request with `logprob_start_len >= 0`
that asks for at least one prompt logprob when the engine cannot score every
prompt position: models that narrow their prefill rows (DeepSeek V4.1's CED
decoder keeps only each prompt's last window for the LM head). The data plane
reports this capability at startup and the host's ingress checks it before
admitting the request, so the data plane never has to. The ingress also
refuses multimodal prompts (their media positions carry content-hash ids,
not tokens) and any prompt whose client-supplied `input_ids` fall outside
the vocabulary. `logprob_start_len=-1` is always accepted.

Under pipeline parallelism (`--pipeline-parallel-size > 1`) the last stage scores the prompt
rows and the commit path carries both logprob vectors to the other stages
with the sampled tokens. Under query context parallelism
(`--query-context-parallel-size N`) the prompt rows of a chunk live on the
rank whose shard holds them. Because the LM head is vocab-sharded over the
same ranks, the ranks gather the planned rows' activations to the group and
every rank scores the whole plan, so each rank's
`--input-logprob-chunk-tokens` chunks cover the chunk's planned rows exactly
as without sharding (the per-chunk transient of the row above is the same),
and the result is identical on every rank. The ranks gather the sampled rows
only after scoring the prompt rows.

In a disaggregated deployment the prefill node and the decode node each
return their own frames, exactly as SGLang's do: the prefill node's finished
frame carries `input_token_logprobs` (and the bootstrap token under
`output_token_logprobs`), while the decode node's frames carry
`output_token_logprobs` only and never `input_token_logprobs`. The prefill
node forwards the bootstrap token's logprob to the decode node, so the decode
node's `output_token_logprobs` covers every generated token. Merging the two
into one response is the router's job: it joins the prefill node's prompt
logprobs with the decode node's output, just as it does for SGLang.

`top_logprobs_num=k` (1 to 20) adds each position's `k` most likely tokens,
most likely first, as `(logprob, token_id)` pairs: `input_top_logprobs`
beside the prompt logprobs (`null` for the first position, like its value)
and `output_top_logprobs` beside the sampled token. They come from the same fp32 log-softmax as the
values. The engine computes them where the forward runs eagerly, so the
ingress takes `top_logprobs_num` only for a request whose every token is
sampled in its prefill (`max_new_tokens` 0 or 1, as an `echo` scoring request
sends) and with `--logprob-order torch`; a longer generation, pipeline
parallelism and disaggregated prefill and decode get a 400.
`token_ids_logprob` is not supported yet.

This runtime requires a `tokenspeed-scheduler` build that has
`RequestSpec.max_cached_prefix_tokens` (the admission-probe bound; see
`docs/design/scheduler.md` §1): every admission sets it, so an older scheduler
fails at the first request, not only at the first prompt-logprob request.

### RL weight updates

An RL trainer's operations are control operations on the engine's wire
(`zmq_wire.CONTROL_REQUESTS`). The frontend that drives the engine sends each
to every engine of the replica and gets every engine's reply, through the
engine's client library (`ts-client`, or its Python binding,
`tokenspeed_engine.FrontendListener`):

- update coordination: `PauseSchedulerReqInput`, `ResumeSchedulerReqInput`,
  and `FlushCacheReqInput`;
- NCCL weight sync: `InitWeightsUpdateGroupReqInput`,
  `UpdateWeightsFromDistributedReqInput`, and
  `DestroyWeightsUpdateGroupReqInput`;
- checkpoint loads: `UpdateWeightsFromMooncakeReqInput` and
  `UpdateWeightFromDiskReqInput`;
- memory control: `ReleaseMemoryOccupationReqInput` and
  `ResumeMemoryOccupationReqInput`.

TokenSpeed serves no HTTP route for them. `ts serve`'s gateway (SMG's direct
lane) serves them under its `/v1/rl` routes (`--enable-rl`), with the
SGLang-compatible route names and bodies: each POST route is a control call
of the same name on every engine of the worker, its JSON body the call's
argument, read with the route's field names and defaults
(`ts-control/src/calls.rs`): `pause_generation`, `continue_generation`,
`init_weights_update_group`, `destroy_weights_update_group`,
`update_weights_from_distributed`, `update_weights_from_disk`,
`update_weights_from_mooncake`, `release_memory_occupation`,
`resume_memory_occupation`, `rebalance_experts` and `flush_cache`. The GET
routes, such as `get_weight_version`, have no call, and a response's
`weight_version` stays the one the engine registered with. Attention data
parallelism of any size is
supported: the scheduler completes an operation only in a round where every
DP rank holds it (see
[Weight updates under attention DP](#weight-updates-under-attention-dp)).
Real rollout log probabilities require `--enable-output-logprobs`.

A one-rank world (TP1, no DP) defaults `NCCL_BUFFSIZE` to 64 KiB for its
process, since its own communicators move no data between peers. NCCL reads
the size once per process, so the NCCL group that `init_weights_update_group`
joins inherits it, and weight broadcasts stage through those small buffers;
the engine warns when it joins. For RL weight sync on a single-GPU engine, set
`NCCL_BUFFSIZE` in the server environment (for example `4194304`, NCCL's
default); an explicit setting is never overridden.

#### Releasing GPU memory (`--enable-memory-saver`)

Set `--weight-memory-policy cpu_backup|discard` explicitly whenever
`--enable-memory-saver` is enabled. The host Python package, native host and
kernel package must be built from matching sources; an older native host is
rejected before device initialization. See [weight memory policies](../serving/weight-memory.md)
for the update contract and validation procedure.

`ReleaseMemoryOccupationReqInput` frees GPU memory between rollouts so a
trainer colocated on the same GPUs can use it;
`ResumeMemoryOccupationReqInput` maps it back. Both take optional `tags`; a
release without tags frees every region the engine has, a resume without tags
restores whatever is released:

| Tag | Memory | On resume |
| --- | --- | --- |
| `kv_cache` | the cache arena's device regions | zeroed; a PD engine registers it with the transfer engine again |
| `weights` | model and draft parameters, persistent attention/runtime buffers and shared workspaces | parameters use CPU backup or remain invalid until a complete update; frozen drafts and attention/runtime buffers retain CPU backup |
| `cuda_graph` | the decode CUDA graphs' memory pool | discarded; replays rewrite it |
| `acl_graph` | Ascend decode graph private pools | `--acl-graph-memory-policy` selects `discard` (default) or `cpu_backup`; see [Ascend Memory Saver](../serving/ascend-memory-saver.md) for eligibility, dependencies and wake order |
| `nccl` | NCCL communicator buffers (`ProcessGroupNCCL.suspend`); requires a PyTorch build with suspend support and NCCL 2.29.7 or later | resumed in place |

A release waits until the scheduler is drained, and on a disaggregated
(`--disaggregation-mode prefill|decode`) engine also until no request is
bootstrapping, no pages are pinned for a transfer and the transfer peer holds
no sender or receiver. While a release is draining or memory is released, a
disaggregated engine finishes new requests with an abort. Weight updates are
refused while `weights` or `nccl` is released, so the RL order is: release
everything, train, resume `["nccl", "cuda_graph", "weights"]` (without `nccl`
on an older NCCL), push the new
weights (`UpdateWeightsFromMooncakeReqInput`), resume `["kv_cache"]`. With `discard`,
KV must be released before the weight update and cannot resume until every rank
has loaded and committed the complete version. Under either policy, a weight
load that fails after it started requires a restart; an update that any rank
refuses before loading runs on no rank and can be retried. A bare resume of all
tags immediately after discard is therefore invalid. Sparse KV
offload keeps its pinned Host history mapped across a release and zeroes it on
resume. Persistent attention/runtime buffers and shared workspaces are backed
up with the `weights` tag, retaining their addresses and contents. Other device
memory, including communication workspaces such as symmetric memory or DeepEP
buffers and prefill CUDA graph capture pools, stays resident.

With attention DP, every rank must stop admissions and drain before any rank
releases memory. Send the release to every DP engine concurrently; a release
itself stops admissions, so a separate pause is unnecessary. A peer explicitly
paused with `wait` or `abort` may also satisfy the drain. An idle engine that
has not paused prevents release. After a partial or staggered resume, no DP
rank forwards until every region released on every rank has been restored.

Queued weight operations finish before a release frees memory. If a PD engine
is paused with buffered requests, release is refused: resume and drain those
requests first. While any region is released, a pause is refused; resume the
memory first.

With memory saver enabled, startup skips the disposable CUDA-graph memory
probe and captures the serving graphs once. The installed memory saver cannot
destroy a tagged probe pool and then capture again. Graph memory is therefore
not reserved by that probe; leave headroom in `--gpu-memory-utilization`.

`UpdateWeightFromDiskReqInput` reloads the weights in place from a checkpoint
directory (`model_path`, and `load_format`, which defaults to the server's).
It takes the same scheduler path as the distributed and
Mooncake updates: the `weight_version` checks, the attention-DP same-round gate,
a cache flush before the load, and the replica-wide result. The reply counts
the checkpoint tensors actually read, and a checkpoint that yields none is a
failure. Load formats that do not read checkpoint files (for example `dummy`)
are refused. The checkpoint is streamed the way the startup load streams it,
so a model that reads tables from its checkpoint directory (DeepSeek-V4.1's
Engram tables) reads them from the new one.

The request is refused, with nothing written, when the startup loader
transformed the model's weights after loading them, because a checkpoint holds
those weights untransformed: quantized checkpoints (FP8, MXFP4, NVFP4,
compressed-tensors), and MoE layers whose kernel repacks the experts, which
includes the FlashInfer TRT-LLM and CUTLASS kernels for unquantized experts.
Restart the engine with the new checkpoint instead. Unquantized dense models,
and unquantized MoE on a kernel that keeps the checkpoint layout (the Triton
kernel, or the Gluon kernel on gfx950), reload in place.

For a safetensors checkpoint the shard headers are read before the first
write. A shard shorter than its header declares (for example, one still being
written) or a tensor whose shape differs from the same name in the checkpoint
the model holds fails the request with the weights unchanged. The held shapes
are captured from the files selected at startup, so this check survives removal
of the original source. A dummy/config-only startup snapshots already-local
safetensors headers if readable; it does not download weights for this check.
Unreadable optional dummy headers produce a warning and an empty snapshot.
Without a snapshot (including object-store streams and loaders that do not
provide canonical checkpoint shapes), only the new shards' header validity is
checked, without a held-source shape comparison. A failure after
the load has started says that the worker's weights may now mix the two
checkpoints: reload a complete checkpoint or restart the engine before relying
on its output. The weight version does not advance on any failure.

`UpdateWeightsFromTensorReqInput` (colocated CUDA-IPC updates) fails before
anything reaches the scheduler: TokenSpeed's scheduler does not implement the
CUDA-IPC receive path. Use the distributed or disk update, or the Mooncake
update described below.

### Weight updates under attention DP

With `--data-parallel-size > 1`, the frontend sends every weight operation
to every attention-DP engine and combines their replies.
Each scheduler queues the op and completes it only in a round where every DP
rank holds the same kind of op at the head of its queue, decided on the
per-round DP all-reduce that already carries flush intent. One op completes
per round. TokenSpeed then MIN-reduces the device result across the replica
before it publishes the L3 weight version, so a failure on one rank fails the
update everywhere. A rank whose peer never receives the op waits
indefinitely, as with a cache flush. The design rationale is in
`docs/design/event-loop.md`.

The engine does not wait for running requests before a load: a request that
runs across one generates under both weights. Pause first (see the
trainer-side contract below) when that matters.

### Mooncake weight updates

Install a Model Updater SDK provider in every scheduler environment and select
its import path with `--model-update-sdk-module`. TokenSpeed supplies the update
session and control-plane coordination; the provider owns store access, model
support and publication metadata. The standalone WeightStore receiver is supplied
by an external plugin rather than bundled with the runtime. Follow that
provider's documentation for its module path, dependencies and configuration.

`UpdateWeightsFromMooncakeReqInput` loads one committed checkpoint version
that the RL trainer published to a Mooncake weight store through the Model
Updater SDK. Fields: `version` (an integer), `flush_cache` (default true),
`weight_version` (optional), and `snapshot` (optional SDK publication metadata
passed unchanged to the provider). Every scheduler process reads its own shard
with its global rank as the SDK reader rank, on the forward thread, ordered
against forwards like the distributed update. The reply arrives only after
every worker finished its read.

Start the server with the four `--model-update-*` flags (table above): the
engine imports the SDK module lazily on the first update, and a missing
module fails that update with a clear message rather than failing startup.
`--model-update-draft-weights retain` updates the target model only.
`refresh` streams the target and the speculative draft model (every pipeline
stage that holds draft weights). Both policies notify the drafter afterwards
like the distributed update does.

`flush_cache` and `weight_version` follow the distributed update's rules
with one default: a flushed Mooncake update publishes `weight_version =
str(version)` when none is given (an explicit value wins). An unflushed
update keeps the current namespace unless one is given, and with L3 storage
a new `weight_version` still requires `flush_cache=true`. A successful update
stamps the version into generation metadata.

Trainer-side contract:

- Pause dispatch at the router, or the engine (`PauseSchedulerReqInput`),
  before calling and resume after the reply: requests that run across the
  load generate under both weights. The scheduler's control thread blocks
  for the duration of the SDK read, so load reporting, PD transfer polling,
  and health responses stall on every worker.
- While PD transfers or Host write-backs are in flight on any replica rank,
  the engine rejects `flush_cache=true` (and skips the load). Retry after
  they drain, or send intermediate updates with `flush_cache=false` and
  flush on the last one.
- Model update session: the SDK streams `(name, tensor)` pairs into each
  model's `load_weights` in many partial calls. The runtime brackets the
  models in a weight-update session (`begin_weight_update` /
  `end_weight_update` on `BaseCausalLM`) so a model derives its post-load
  state once, after the last chunk: `BaseCausalLM` defers every
  `post_load_weights` call made while the session is active and runs it once
  at the end, so a model's loader needs no session awareness of its own. The
  update rewrites the absorbed MLA `w_kc`/`w_vc` and the KDA conv banks in
  their existing storage (captured CUDA graphs keep valid addresses; a
  geometry change is an error). In-place one-shot transforms such as the
  LoRA norm scale fold apply only to the parameters this update reloaded,
  and fused parameters assembled from several checkpoint tensors (the NextN
  drafts' `q_a_proj`/`kv_a_proj_with_mqa`, GLM's FP8 indexer `wk` weight and
  scale) may straddle chunks. When the session ends, it rejects an update
  that streamed one half without the other. The session also screens every
  chunk for KV-cache scales other than one (the runtime writes and reads KV
  caches at unit scale): it loads such an update to completion and then
  rejects it, like the distributed update's. Models outside `BaseCausalLM`
  take no session hooks.
  The distributed update uses the same session.
- The engine does not roll back a failed update (`success: false`): the SDK
  may already have rewritten part of the parameters on some ranks, so the
  engine may be serving a mix of old and new weights, and replicas may
  disagree. The engine keeps the current weight version. Re-issue the update
  (a successful retry streams the whole checkpoint and restores consistency)
  or restart the engine before resuming dispatch. The same holds for the
  distributed update.

## Scheduler and memory

By default, Host L2 allocation honors PyTorch's original allocator environment variables;
TokenSpeed does not temporarily override the user's registration or thread
settings. With no registration option set, NVIDIA uses the original serial
path. On ROCm the launcher instead defaults to parallel registration
(`pinned_use_hip_host_register:True,pinned_num_register_threads:64`), which
page-locks large buffers faster than serial `hipHostMalloc`, most of all on
cloud VMs behind a virtualizing IOMMU, where serial allocation of a large Host
L2 can hold startup for a long time. Setting any registration
option, in either the `cuda` or `hip` spelling, keeps your choice.

On hosts with kernel NUMA balancing enabled (`/proc/sys/kernel/numa_balancing`
nonzero), ROCm keeps the serial `hipHostMalloc` default instead. Registered
buffers are private anonymous memory that NUMA balancing migrates between NUMA
nodes, and each migration makes the GPU driver suspend the process's queues
while it revalidates the registered range, which stalls decoding requests;
`hipHostMalloc` memory is a shared mapping that NUMA balancing skips. To keep
parallel registration on such a host, disable NUMA balancing
(`sysctl kernel.numa_balancing=0`); setting the registration options explicitly
on a host that keeps NUMA balancing brings the stalls back.
To opt into parallel page touching and `cudaHostRegister` on NVIDIA, set before
startup:

```bash
export PYTORCH_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
```

The legacy name `PYTORCH_CUDA_ALLOC_CONF` remains supported by PyTorch; older
builds that ignore `PYTORCH_ALLOC_CONF` require this legacy name. Keep any
existing allocator options in the same value. `pinned_num_register_threads`
accepts powers of two from 1 to 128; use 1 for serial page touching, or disable
registration with `pinned_use_cuda_host_register:False`.

The parallel task count is not the thread-pool size: PyTorch 2.14 creates a
persistent 128-thread pool on the first sufficiently large parallel registration.
Choosing 2 or 4 tasks still creates that pool. Leave registration disabled or
use one task in environments with tight thread or virtual-memory limits.
These options affect all PyTorch pinned allocations, including the snapshot
pool. They do not bind CPUs or memory to NUMA nodes.

On NVIDIA, TokenSpeed binds the Host L2 and snapshot pools to the host NUMA
node the GPU reports (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`; this needs libnuma).
Binding reclaims that node's page cache, such as checkpoint files just read,
instead of placing pages on another node, where the GPU's write-through stores
run several times slower and stall its other kernels meanwhile. Pages that
PyTorch's parallel registration threads touch keep those threads' policy.

The L2 buffer uses a 4 KiB-aligned view when the Disk tier requires direct I/O
alignment, or on NVIDIA with the native allocator and registration enabled.
Its alignment padding is included in the Host memory budget. Both ratio and
explicit sizes stay within their original pinned bucket by dropping whole
LCM blocks when possible. Other policies keep their original allocation sizes.

| Parameter | Purpose |
| --- | --- |
| `--max-model-len` | Maximum sequence length. If omitted, TokenSpeed uses the model config. |
| `--gpu-memory-utilization` | Fraction of GPU memory used for model weights and KV cache. Lower it to leave headroom. |
| `--max-num-seqs` | Maximum number of active sequences the scheduler may process concurrently. |
| `--chunked-prefill-size` | Token budget the scheduler may issue in one iteration; it also bounds the multimodal placeholder tokens one encoder call produces (an item larger than that runs alone). Defaults to `8192`. Set `-1` to disable chunked prefill. On Muse Spark with Iris owned-row prefill (gfx950, attention TP 4 or 8), chunks above 8192 tokens stay on the owned-row layout instead of replicated rows: their attention-output and expert sums are then taken in another order, and the owned-row buffers grow with the chunk size (three per-rank buffers of that many 8192-wide BF16 rows), up to 24576 rows: larger chunks replicate their rows; `--numerics rl-bitwise` keeps 8192. |
| `--prefill-chunk-yield-tokens` | Prefill servers: the room, in tokens, a prefill chunk that cannot finish its prompt makes for bootstrapped prompts waiting behind it that fit whole (counted past their prefix hit), so they run complete in the same forward instead of waiting for the long prompt's chunk to pass. The chunk ends on an earlier page and gives up fewer than N plus one page, only while such prompts wait and only what they take, so the long prompt keeps about half of every round or more. `0` (default) is off: no chunk gives way; at most half of `--chunked-prefill-size`; a decode server ignores it. Whatever N, a prefill server fills the budget a chunk leaves on its own with bootstrapped prompts that fit whole in it; [scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue) describes both. |
| `--max-prefill-tokens` | Prefill token budget used when chunked prefill is disabled. Defaults to `8192`. |
| `--prefill-scheduling-policy` | Select local engine prefill admission order: fifo preserves submission order; short-prefill-first ranks remaining work after reusable Device/Host prefixes, including replay work, with stable ties and oldest-request protection after eight successful bypasses. Both policies keep resident chunks first. Unset preserves the default or the legacy short-prefill flag; cannot be combined with `--enable-short-prefill-first` ([scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue)). |
| `--enable-short-prefill-first` | Legacy flag temporarily retained for backward compatibility. Use `--prefill-scheduling-policy short-prefill-first` for new configurations and migrate existing uses to that option. Selects the same short-prefill-first policy on prefill and aggregated servers. Cannot be combined with `--prefill-scheduling-policy`. Off by default, preserving submission order ([scheduler §1.1](../design/scheduler.md#11-head-of-line-an-incomplete-prefill-holds-the-queue)). |
| `--prefill-decode-interval` | After a round that runs a prefill chunk, run this many decode rounds before the next prefill round, unless no decode can run or `--prefill-interval-min-decoding` waives it. Every chunk starts a new interval, but no prompt is held back more than this many decode rounds in total (per chunk under `--max-consecutive-prefill-rounds`; below `--prefill-interval-min-decoding` the count may pass it), so running decodes stall less often and, while that threshold is met or unset, TTFT grows by at most this many decode steps; below it, one decode round follows each run of at most `--max-consecutive-prefill-rounds` prefill rounds that held decodes back. Aggregated serving only. `0` (default) is off; nonzero values are mutually exclusive with the [DP prefill gate](../design/prefill-delay.md) ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-decode-min-interval` | After every round that runs a prefill chunk, run at least this many decode rounds before the next prefill round, unless no decode can run or `--prefill-interval-min-decoding` waives it. Unlike `--prefill-decode-interval`, this floor still applies once a prompt has been held back for its full interval, so a long prompt's chunks alternate with decode rounds instead of stalling running decodes back to back. Aggregated serving only. `0` (default) is off; nonzero values are mutually exclusive with the [DP prefill gate](../design/prefill-delay.md). |
| `--max-consecutive-prefill-rounds` | With `--prefill-decode-interval`: the most back-to-back prefill rounds that hold a decode back while an overdue prompt suspends the interval. The round that reaches it owes the decodes the whole interval again, and a prompt's held-back count restarts whenever one of its chunks runs, so the interval's bound applies to each chunk. Rounds with nothing to decode, and in mixed mode rounds that decode beside their prefill, end the run. Aggregated serving only. `0` (default) keeps the unbounded suspension ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-interval-min-decoding` | With `--max-consecutive-prefill-rounds` (which needs `--prefill-decode-interval`): the decode rounds of `--prefill-decode-interval` and `--prefill-decode-min-interval` are owed only while at least this many requests are ready to decode. With fewer, waiting prompts are prefilled at once instead of waiting out the interval, but once `--max-consecutive-prefill-rounds` prefill rounds in a row have held a decode back, the next round decodes, so the few running decodes stall at most that many prefill rounds at a time. This trades the running decodes' token latency for first-token latency while few requests decode; at or above the threshold nothing changes. Request slots (`--max-num-seqs`) still count prefilling and decoding requests alike. Aggregated serving only. `0` (default) always owes them ([scheduler §3.3](../design/scheduler.md#33-fused--one-engine-everything-local)). |
| `--prefill-attempt-interval` | ALL attempt interval, in scheduling rounds, for the [DP prefill gate](../design/prefill-delay.md): every rank with decode work must also have eligible prefill work to open the window. Set together with `--prefill-any-attempt-interval`, with `1 <= ALL <= ANY`; leaving both unset (default) disables the gate. Aggregated (fused) serving only (`--disaggregation-mode null`); mutually exclusive with nonzero `--prefill-decode-interval` or `--prefill-decode-min-interval`. |
| `--prefill-any-attempt-interval` | ANY attempt interval, in scheduling rounds, for the [DP prefill gate](../design/prefill-delay.md): one eligible rank is enough to open the window. Must be set together with `--prefill-attempt-interval` and be at least its value (`1 <= ALL <= ANY`). This is an admission opportunity, not a hard TTFT deadline. Aggregated (fused) serving only (`--disaggregation-mode null`); mutually exclusive with nonzero `--prefill-decode-interval` or `--prefill-decode-min-interval`. |
| `--prefill-single-round` | One prefill round per window for the [DP prefill gate](../design/prefill-delay.md#1-the-two-attempt-points): the round after a prefill round is not an ALL point while any rank has decode work, so a backlog does not drain in consecutive prefill rounds; the next ALL point is `--prefill-attempt-interval` rounds later. An idle engine still admits at once, and ANY points are unchanged. Off by default; requires `--prefill-attempt-interval` and `--prefill-any-attempt-interval`. |
| `--max-total-tokens` | Override the automatically calculated token pool size. |
| `--enable-state-checkpoint-in-forward` | Hybrid (recurrent-state) models: the prefill forward that spans the last prefix-page boundary before a long prompt's replay tail (normally the final token) also writes the recurrent state there, so a later request that resends the prompt or diverges from it after that boundary resumes there. No extra prefill round; that forward holds one more state block. The recurrent-state checkpoints, and their KV tails, that a next turn re-rendering the end of the previous prompt and its reply cannot resume at are then kept out of the prefix cache. On prefill and fused servers this is the prompt end when it lies inside the page that boundary starts and the request did not resume past it; a prompt end published at the request's finish, as on a prefill server, is kept if the state at the boundary has left the cache by then. On fused servers it is also every finish past the prompt end, including that of a prompt too short to have such a boundary. A next turn that repeats the previous reply verbatim therefore resumes at an earlier checkpoint and recomputes the reply. Requires prefix caching; a decode server ignores it; startup refuses it unless every State group is GDN (FlashInfer prefill, a prefix granularity that is a multiple of its 64-token scan chunk), KDA, or Qwen4-Exp PLE. With prefill graphs, the GDN layers of a forward that writes one stay captured; every captured shape shares one scan scratch of (largest prefill-graph token capacity / prefix granularity) recurrent states in the scan's state dtype. The KDA layers of such a forward run at their eager breaks and scan each checkpointed row's tokens before its checkpoint a second time. When a request publishes an in-forward checkpoint past the one it resumed from, which its own predecessor wrote past an earlier one, that earlier checkpoint -- two turns back on the conversation -- is evicted early from the device and host caches, and no new store or eviction write-back copies it to host, unless another request also resumed from it, or acquired or republished it after the conversation's previous turn resumed there, so multi-turn traffic keeps more live prefixes cached. On a prefill server, a prompt too short for the in-forward checkpoint (by default, one no longer than the chunk budget) whose end lies inside a prefix page also leaves only its full pages in the prefix cache, with no recurrent state and no KV tail at its end; a longer prompt that repeats it whole resumes at an earlier checkpoint instead, a page-aligned prompt end keeps its state, and a fused server keeps short prompt ends. Off by default ([scheduler §1.2](../design/scheduler.md#12-state-groups-two-slots-natural-checkpoints)). |
| `--enable-prefix-caching` / `--disable-prefix-caching` | Enable or disable prefix cache reuse. |
| `--enforce-eager` | Disable device-graph execution (CUDA Graph on CUDA, ACL Graph on NPU). |
| `--disable-prefill-graph` | Keep prefill eager while leaving decode device graphs enabled. |
| `--decode-monokernel` | Run each decoder layer's small decode steps as one persistent monokernel launch on gfx950 ([decode monokernel design](../design/monokernel.md)). Off by default. Models: Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`), Muse Spark (`MuseSparkForConditionalGeneration`, with its DFlash2 draft), and Inkling 2 (`Inkling2ForConditionalGeneration`, and `Inkling2LoopForConditionalGeneration` for looped checkpoints). Startup fails when a layer cannot be packed; larger steps keep the regular path. |
| `--dense-fp8-small-m {none,qkv}` | Muse Spark on gfx950: `qkv` runs decode and verify forwards' QKV projection at 33-128 rows as an FP8 GEMM (per-row FP8 activations, a per-channel FP8 weight copy made while the weights load; its memory is logged at startup, and releasing `weights` releases it (contents restored on resume)). Prefill and extend forwards stay BF16, so prompt K / V stays BF16. Startup refuses what it cannot serve (for example TP8, other GPUs, `--weight-memory-policy discard`, `--model-update-config`). A numerics change: refused under `--numerics rl-bitwise` and `--batch-invariant-collectives`. `none` (default) keeps BF16. |
| `--monokernel-stuck-record-dir` | With `--decode-monokernel`: a directory on tmpfs (for example `/dev/shm`) where each rank keeps its stuck-poll record file; the file is GPU-registered host memory, and a disk filesystem's periodic writeback of it stalls decode. A launch poll that gives up writes what it waited for there before the launch traps, so the record outlives the process. Without it the records stay in pinned memory and are logged when the failure reaches Python. |
| `--inkling2-loop-num-passes` | Looped Inkling 2 checkpoints with `loop_config.is_varloop=true`: run the looped core this many times (at least 1) instead of the checkpoint's `num_passes`. Each pass is 12 more layer visits, each with its own KV cache and convolution state unless `--inkling2-loop-share-cache` is set. DSpark drafts read hidden states at fixed visits, so with a draft model only the checkpoint's count is accepted; model-free `DUMMY` drafting serves any count. With `--decode-monokernel` each visit takes one of a step's 64 launch tags, so the 24-layer checkpoint serves at most 4 passes there. Unset by default; other checkpoints refuse it. |
| `--inkling2-loop-share-cache` | Looped Inkling 2 checkpoints with `loop_config.is_varloop=true`: every pass of a core layer reads and writes that layer's one KV cache, so the KV pool holds one cache layer per decoder layer regardless of the pass count; each visit keeps its own convolution state. Off by default; other checkpoints refuse it. |
| `--disable-kda-prefill-graph` | Disable KDA prefill CUDA graphs while retaining ordinary prefill and decode graph settings. Enabled by default for supported `cutedsl_kda` prefill attention when prefill graphs are enabled. |
| `--kda-history-capacity` | KDA models: how many accepted decode records each request keeps per KDA layer, counting the verify window, before they are folded into the dense recurrent state. Defaults to 16; it must be at least the verify width (`--speculative-num-draft-tokens`), so a window wider than 16 requires setting it. A smaller capacity shrinks the per-request workspace taken from the KV cache budget but folds more often (at the verify width, every round that accepts a token). Cache checkpoints are the same either way. |
| `--disable-cudagraph-memory-reserve` | Size the KV cache from free memory instead of reserving what the device graphs will cost and, on CUDA, what startup keeps resident. |
| `--max-cudagraph-capture-size` | Largest decode batch size to capture as a device graph. |
| `--cudagraph-capture-sizes` | Explicit decode batch sizes to capture as device graphs. |
| `--prefill-graph-capture-token-sizes` | Total input-token capacities per forward, summed across the batch. Shorter inputs are padded. |
| `--prefill-graph-decoder-capture-token-sizes` | CED decoder graph capacities in retained token rows. By default, sizes follow the decoder window. Explicit sizes may exceed the largest encoder bucket within the forward token budget and per-rank request capacity. |
| `--prefill-graph-capture-batch-sizes` | Request capacities for inline recurrent prefill capture. Indexed GDN captures one capacity per bucket, capped by the bucket's token count. It uses the largest configured count or defaults to `--max-num-seqs` per attention-DP rank. Empty slots take zero tokens. Other recurrent scans capture each compatible count and default to `4` within the bucket's valid range. They reserve one token per empty slot. Batches exceeding the captured capacity run their recurrent layers at eager breaks. |
| `--retraction-snapshot-host-gb` | Explicit size, in gigabytes, of the per-rank pinned Host pool that holds a retraction image's tail (a retracted request's blocks of groups Host L2 never holds, a state group's unpublished input block, and its slot state; the published blocks, the partial last page and the live state block included, go to Host L2 and stay pinned there until the request is restored; with `--disable-kvstore` the pool holds whole images). Wins over `--retraction-snapshot-ratio` when set; `0` (the default) means not set, like `--kvstore-size` against `--kvstore-ratio`. A request a capacity retraction suspends is imaged here and resumes exactly where it stopped once the image is copied back; nothing is recomputed. When no resident's image fits -- the pool or its rows are exhausted -- the scheduler aborts the newest resident instead (finish `err_type` 524, see "Retraction snapshot pool" below), so the pool bounds how much can be suspended at once, never how long an admission waits. Fused and decode roles only; the prefill and encode roles never retract and ignore it with a log. Allowed under `--kv-parallel-size > 1`. |
| `--retraction-snapshot-ratio` | Size of the retraction snapshot pool as a multiple of this rank's Device KV capacity (the base `--kvstore-ratio` scales too), used when `--retraction-snapshot-host-gb` is not set. Unset (the default) derives the pool at device build: 0.1 of the Device KV without the Host KVStore (whole images, kept cheap to pin; `1` uses the Device KV pool's usable LCM-block count, with request rows limited separately), else the image tails of `--retraction-snapshot-max-requests` requests (table below). An explicit `0` is the one way to run **without a pool**: nothing can be imaged, so every capacity block aborts its victim (the newest resident). |
| `--retraction-snapshot-max-requests` | Slot-state image rows of the retraction snapshot pool, that is, the most requests suspended at once, and the request count the derived pool size is multiplied by. `0` (the default) derives to the rank-local resident capacity C: B+E on decode and B on fused, where B is max-num-seqs divided by attention-DP size. An explicit positive cap is preserved. Refused with `--retraction-snapshot-ratio 0`, which has no rows to size. When no row is free the scheduler aborts a resident rather than waiting. |
| `--debug-force-retraction-interval` | **Test only.** Every `N` scheduler plans retract the oldest quiescent decoding request (`N > 0`), or with `-N` the one prefilling request between its chunks, without capacity pressure, so a test run exercises the suspend/restore path on every request (the bitwise continuation oracle of [Numerics](../design/numerics.md)). Refused with `--retraction-snapshot-ratio 0` (no pool to image into). `0` (the default) is off; never set it in serving. |

For pure prefill, token capacities count newly computed tokens, not cached
prefixes or each request's full sequence length. Two requests extending by
868 and 869 tokens use the 2048-token bucket and request capacity 2 when
configured. A smaller batch can reuse that capture if there is room for its
dummy request slots. These settings do not replace the scheduler's
`--max-num-seqs` limit.

`--prefill-graph-capture-sizes` remains a compatibility alias for
`--prefill-graph-capture-token-sizes`. Specify only one spelling per command.
Both populate the existing `prefill_graph_capture_sizes` Python field.
Unset token sizes use the existing default ladder. Unset batch sizes capture 4
requests per token bucket, capped by `--max-num-seqs` per data-parallel rank and
the bucket, and at least the request count that fits each token bucket within
the model context.

`--chunked-prefill-size` is intentionally separate from
`--max-num-batched-tokens`: in TokenSpeed it is the scheduler's per-iteration
issue budget, while `--max-total-tokens` controls the global token pool.

For NVIDIA L2 buffers, `--kvstore-host-register-chunk-size 1` opts into a
continuous, OS-page-aligned mapping registered in sequential chunks of at most
1 GiB. Fractional GiB values are accepted if they specify whole OS pages.
The default `0` retains the PyTorch allocator. This controls registration
chunk size, not KV cache pages or OS page size. Different ranks register
concurrently; add `--kvstore-host-register-serialize` to serialize their
registrations with a node-local, per-user lock. Serialization requires a
positive chunk size. Workers must share the same `XDG_RUNTIME_DIR`, or the
same `/tmp` when it is unset. The lock directory must belong to the current
user with mode `0700`; without `XDG_RUNTIME_DIR`, TokenSpeed creates
`/tmp/tokenspeed-host-register-<uid>`. Lock files use mode `0600`. Symlinks,
hard-linked files, and unsafe ownership or permissions are rejected. The
lock file remains in place after release so workers keep using one inode.
Use an umask that preserves owner access, such as `0077`. Permission validation
errors also identify the process umask as a possible cause.

This path bypasses the PyTorch pinned allocator, including its registration
thread setting and power-of-two reservation buckets. It pins the L2 payload
rounded up to OS pages. Snapshot and slot-state pools keep the original
PyTorch allocation policy. Failed registration releases completed chunks;
Tensor views retain the mapping. Final release waits for the allocating
worker's CUDA device, unregisters every chunk, then unmaps it. Chunking reduces
individual registration size, not total pinned memory or host budget checks.

Registration chunks are rounded down to multiples of both the Host LCM block
and the OS page size; the requested limit must fit at least one such unit.
CUDA DMA may not span separate registrations. Keeping each LCM block within
one registration preserves the existing per-field DMA and mapped-host kernel
transfer paths without splitting their cache geometry.

## Parallelism

| Parameter | Purpose |
| --- | --- |
| `--tensor-parallel-size`, `--tp` | Familiar alias for setting attention tensor parallel size. |
| `--attn-tp-size` | Tensor parallel size for attention. |
| `--kv-parallel-size` | KV parallelism (KVP): shard full-history KV pages (MLA/DSA latent and index-K, DeepSeek V4.1 global KV) cyclically over a consecutive subgroup of attention TP; must divide `--attn-tp-size`. Each rank then stores one shard of every request's pages, so the KV capacity per GPU grows by that factor and the DSA indexer scores only owned pages. Aggregated and PD decode engines require matching `--decode-context-parallel-size`. PD sides shard their caches independently (a transfer edge copies only the pages both its prefill rank and decode rank own); the prefill role writes them with or without `--query-context-parallel-size`. GPU MLA/DSA speculative decoding is supported within each backend's device, dtype and draft-attention capabilities: the recipe shards the draft group like the target's, FlashMLA verification uses per-query local causal lengths and GPU DSA uses causal Top-K selection; non-causal DSA block drafts remain unsupported. The Host KVStore, retraction snapshot pool and L3 storage (`--kvstore-storage-backend`) use the same cyclic owner translation. L3 keys name a payload replica so an allocation may restore on a different owner; startup rejects head-partitioned fields in page-sharded groups. For Device/Host copies, the scheduler allocates every Host block in its Device block's residue class and each rank copies the blocks it owns. |
| `--decode-context-parallel-size` | Decode context parallelism (DCP) in aggregated or PD decode engines: every rank attends the KV pages it owns under `--kv-parallel-size` and the partials are merged across the KVP group by their log-sum-exp (`docs/serving/parallelism.md`). Requires `--disaggregation-mode null` (the default) or `decode` and must equal `--kv-parallel-size`, which requires it in turn on those roles: a sharded cache has no other decode, so the launch names the compute explicitly. The backends key the DCP path on the mapping's KVP size, which the drafter's decode-shaped steps on a sharded prefill engine take as well. 1 (default) is off. |
| `--attn-head-tp-size` | Shard the MLA head projections (`q_b_proj`, `kv_b_proj`, `o_proj`) by heads over this many contiguous ranks that hold different rows; the attention exchanges heads for tokens around its core. Over attention-DP ranks (needs attention TP 1, attention DP and `--disaggregation-mode decode`; each rank keeps its own KV) the layout serves decode rows only, so it sets `--disable-prefill-graph` and tunes on a decode step; it admits any `max_new_tokens`, because a retracted request resumes by restore rather than by a recovery prefill. Over the query shards of a prefill engine (must equal `--query-context-parallel-size`) the extend rows run the absorbed sparse prefill through the exchange and none of the decode-only rules apply. Defaults to the ranks holding the same rows: the attention TP size, or 1 (head-replicated) under `--query-context-parallel-size`. See [Parallelism](../serving/parallelism.md#decode-side-tp-layouts-under-attention-dp). |
| `--ple-table-layout` | Qwen4-Exp PLE vocabulary layout. `global_sharded` (default) shards one table across the pipeline stage. `attn_tp_sharded` shards within each attention TP group, replicating across DP. Both support GPU and host storage. With PLE offloading enabled, `shared` maps one complete host table per node and `peer_sharded` maps every rank-owned shard on the same node (the whole table group must fit on that node). Both shared layouts read local IDs directly. The PLE hot cache supports single-table addressing and cannot be enabled with `peer_sharded`. |
| `--lm-head-tp-size` | Vocab-shard the LM head over this many contiguous ranks. Under attention DP the default 1 replicates it; a wider group gathers distinct DP groups' rows before the logits GEMM and transposes the vocabulary shards back. Attention TP greater than one is supported; LM-head and attention TP widths must tile each other. Without attention DP it must equal the attention TP size. Not combinable with `--dp-sampling`; under attention DP, requests asking for prompt logprobs (`logprob_start_len`) are refused. |
| `--tp-batch-invariant` | `none` (default), `attn`, or `attn+dense`: make the head-sharded `o_proj` and the dense `down_proj` column-parallel on hidden (all-gather of the reduction dim, full-K GEMM, all-to-all back to own rows) so no cross-rank sum remains outside MoE and the bits equal a TP1 full-K GEMM. `attn` needs `--attn-head-tp-size` > 1; `attn+dense` also needs a dense TP group wider than attention TP (so not under `--query-context-parallel-size`, whose dense group is 1 or the attention TP width; only `attn` applies there). Both require unquantized `o_proj`; `attn+dense` accepts unquantized or weight-only block FP8 (`w8a16_fp8_block`) `down_proj`. Admission uses the checkpoint's resolved quantization: a quantized checkpoint must exclude `self_attn` in `disable_quant_module`; for `attn+dense`, it must also exclude `dense_mlp` / `mlps` unless the resolved method is `w8a16_fp8_block`. |
| `--head-tp-exchange-max-rows` | Rows per rank the head-TP Lamport exchanges are prepared for (the absorbed query, the latent attention output, and, under `--tp-batch-invariant`, the `o_proj` rows). The symmetric-memory scratch is allocated before CUDA-graph capture; larger forwards fall back to the generic all-to-all. Only used with `--attn-head-tp-size` > 1. 256 (default). |
| `--query-context-parallel-size` | Query context parallelism (QCP) on the PD prefill role: shard every extend forward's rows over the attention TP group, each request split into `2N` near-equal segments with rank `r` computing segments `r` and `2N - 1 - r` against the gathered KV history (the KV write, index-K write, sampled rows and prompt-logprob rows are gathered across the group; the scheduler, cache allocation and PD transfer are unchanged, and `--chunked-prefill-size` keeps counting the whole chunk). Requires `--disaggregation-mode prefill` and must equal both `--attn-tp-size` and `--kv-parallel-size` (the shard is a layout over the sharded pages, so it inherits KVP's rules: Host KVStore, snapshot pool and L3 use the same owner translation); attention DP 1, no `--enable-mixed-batch`, `--dense-tp-size` and the MoE TP×EP group each 1 or the attention TP width; GPU DSA attention with a bf16 KV cache (the gathered write stores native latent rows), checked where the attention config is built. The prefill stays eager -- the GPU DSA backend declares no prefill graph under a shard -- without `--disable-prefill-graph` on the launch. The attention weights are head-replicated unless `--attn-head-tp-size` equals it, which shards them over the shard group. 1 (default) is off. |
| `--dense-tp-size` | Tensor parallel size for dense layers. Defaults to the attention TP width: the full world without DP attention, one replica with it. |
| `--moe-tp-size` | Tensor parallel size for MoE layers. |
| `--data-parallel-size` | Number of data-parallel replicas. |
| `--mm-encoder-tp-mode` | Multimodal encoder parallelism: `weights` shards encoder weights with attention TP; `data` uses TP1 whole-item DP and currently requires aggregate serving or the prefill role. |
| `--enable-expert-parallel` | Set expert parallelism across the selected world size. |
| `--expert-parallel-size`, `--ep-size` | Explicit expert parallel size. |
| `--pipeline-parallel-size` | Pipeline stages for prefill chunk pipelining. Requires `--disaggregation-mode prefill`; forces eager execution; every per-layer parallelism resolves inside one stage's world. |
| `--pp-layer-partition` | Explicit per-stage layer counts, front to back (`"24,24,24,21"`); one entry per stage, summing to the model's layer count. Default: even split with the remainder on the front stages. |
| `--world-size` | Total worker process count across all nodes. |
| `--nprocs-per-node` | Worker process count per node. |
| `--base-gpu-id` | First visible GPU ordinal used on each node. Default 0. |
| `--gpu-id-step` | Spacing between local workers' GPU ordinals. Default 1. |
| `--nnodes` | Number of nodes. |
| `--node-rank` | Rank of the current node. |
| `--dist-init-addr` | Distributed initialization address. |
| `--emulate-rank-zero` | Run only global rank 0 of the configured layout on one GPU, with local stand-ins for its collectives. For single-GPU performance work; outputs are not meaningful. See [Emulating rank 0 on one GPU](../serving/parallelism.md#emulating-rank-0-on-one-gpu). |

Use `--tensor-parallel-size` for simple launches. When attention, dense,
and MoE layers need different process groups, use the TokenSpeed-specific
split knobs.

### Expert placement

| Parameter | Purpose |
| --- | --- |
| `--ep-num-redundant-experts` | Extra physical expert slots per MoE layer for replicas of hot experts (`P = E + R`, must divide over the EP size; needs `ep_size > 1`). Default 0. |
| `--init-expert-location` | `trivial` (default). Otherwise the form is decided in order: inline JSON when the value starts with `{`, a directory of per-rank `*.expert-load.pt` records (merged), an existing `.pt`/`.json` file, else a glob over record files (merged). A `logical_count` `[layers, experts]` load record derives the placement with the EPLB algorithm, a `physical_to_logical_map` `[layers, slots]` pins one exactly. |
| `--ep-dispatch-algorithm` | How routing picks among an expert's replicas; required with any of the flags above or below. `static_with_zero_expert` for models with zero experts (LongCat), `static` otherwise; `dynamic`/`dynamic_with_zero_expert`/`fake` draw at random (refused under `--numerics rl-bitwise` and on replicated-input EP). |
| `--eplb-algorithm` | `auto` (default), `deepseek`, or `deepseek_hierarchical`. |
| `--expert-distribution-recorder-mode` | `stat` (the only mode): count the routes to every physical expert so the `EXPERT_LOAD` profile activity can write each rank's load record when its profile stops and `--enable-eplb` can rebalance from the counters. |
| `--enable-eplb` | Online expert rebalancing: every `--eplb-rebalance-num-iterations` forwards the sampled routing load is rebalanced with the EPLB algorithm and the expert weights move between slots. Requires `--expert-distribution-recorder-mode stat` and a static `--ep-dispatch-algorithm`, both explicit, and `ep_size > 1`; `--ep-num-redundant-experts 0` is allowed (permutation only). `RebalanceExpertsReqInput` triggers a manual cycle. Under a `--numerics` envelope it rides the placement-independent slot-order MoE combine the envelope folds in (`--moe-combine-order slot`). |
| `--eplb-rebalance-num-iterations` | Forwards between two load snapshots; required with `--enable-eplb`, `> 0`. |
| `--eplb-window-size` | Forwards sampled per snapshot (1 ≤ W ≤ interval). The first snapshot is taken after W forwards, then one per interval. Defaults to the entire interval. |
| `--[no-]eplb-balance-draft` | Choose whether to rebalance the draft independently. An explicit choice is required with `--enable-eplb` and an eligible draft. |
| `--eplb-rebalance-layers-per-chunk` | MoE layers whose experts move in one scheduling round; `1..num MoE layers`, default `min(8, target MoE layers)`. Fewer layers per chunk bound the per-round stall. |

All of these apply only to models that opt in to expert placement
(LongCat-Flash, DeepSeek-V4.1-Flash with attention TP1 and MegaMoE,
Inkling2 for static placements, and Kimi-K3 with attention DP
and EP-only MoE, a `static` dispatch and no load recording); other models
refuse them at startup. See
[static expert placement](../serving/parallelism.md#static-expert-placement-with-redundant-experts)
for the record → place → route flow and the two dispatch flavors, and
[dynamic expert rebalancing](../serving/parallelism.md#dynamic-expert-rebalancing)
for the online variant.

## Backend selection

| Parameter | Purpose |
| --- | --- |
| `--attention-backend` | Attention kernel backend. Common values include `mha`, `fa3`, `fa4`, `triton`, `flashinfer`, `trtllm_mla`, and `tokenspeed_mla`. Names are checked against the backend registry at startup, after plugins load, so an installed plugin's backends are accepted too. On SM103 (B300/GB300), `fa4` ranks below every other attention kernel: naming it here or in `--drafter-attention-backend` selects it, and the default selection is unchanged. |
| `--drafter-attention-backend` | Attention backend for the speculative decoding drafter model; accepts the same names as `--attention-backend`. |
| `--enable-qsa-prefill-bf16-scratch` | Opt-in for QSA sparse-attention models (Qwen4-Exp) with `--kv-cache-dtype fp8_e4m3` (or `fp8`) on SM100 to SM107. A target prefill call of at least 2048 query rows copies the FP8 KV pages it can read into a BF16 scratch and attends there with the CuTe QSA kernel's BF16 path instead of the FP8 prefill kernel (by default the native FP8 CuTe prefill kernel on SM107 with 12 query heads per KV head and FlashInfer FA2 otherwise, or the CuTe kernel's FP8 path under a kernel override); smaller or mixed calls, calls whose context exceeds the scratch or 128 cache tokens per query row, decode, verify and drafts keep the FP8 path, and the cache stays FP8. The scratch holds one maximum-length context plus one `--chunked-prefill-size` chunk of pages, with that chunk's remapped slots and attention output; it is reserved from the KV cache budget before the pool is sized, so the pool shrinks by its size (logged at startup). On SM107 with 24 query and 2 KV heads per rank, every such call of 2048 to `--chunked-prefill-size` rows instead reads the FP8 cache directly with the CuTe kernel's FP8 prefill tactic, producing output bitwise equal to the scratch path's output, and only the attention output is reserved; the context limits guard only the copy, so this also serves the longer contexts the scratch would leave to the FP8 prefill kernel. Startup fails for a model without QSA layers, another KV cache dtype (`mxfp8` included), `--chunked-prefill-size` below 2048 or disabled, or a GPU without the CuTe QSA kernel. The decode role, which runs no prefill, reserves no scratch. Part of the L3 storage identity when set. Off by default. |
| `--enable-ple-hot-cache` | Cache rows from offloaded PLE tables in GPU memory. Off by default. Requires a Qwen4-Exp target with PLE layers and PLE offloading. Unsupported targets and cache geometry fail at startup. See [PLE hot cache](../recipes/models.md#optional-ple-hot-cache) for eligible formats, lookup sizes, and memory usage. |
| `--qwen4-exp-flat-kv` / `--no-qwen4-exp-flat-kv` | Qwen4-Exp target and draft KV, GDN, PLE and QSA share one physical plane per pipeline stage. All GDN layers use one state group. PLE and QSA retain their own groups. Full-history tables translate scheduler blocks to contiguous atom pages. State and recent windows retain explicit strides. Requires uniform per-view K/V heads and excludes MXFP8 KV. On by default. Use `--no-qwen4-exp-flat-kv` for the plane-based layout. L3 identity follows the actual cache layout. |
| `--moe-backend` | MoE backend. |
| `--moe-cutlass-fused-finalize` / `--no-moe-cutlass-fused-finalize` | GEMM2 atomic expert combine for unquantized FP16/BF16 MoE on `flashinfer_cutlass`, for both target and draft models. On by default and forced off by `--numerics rl-bitwise`. The fused reduction order is nondeterministic. |
| `--moe-mxfp4-fp8-activation` | Opt-in: run MXFP4 routed experts with FP8 activations. On Hopper this is the FlashInfer cutlass W4A8 MoE (faster than the default W4A16 kernel, a few percent of extra error on expert outputs). Applies to every MXFP4 expert layer, target and draft; startup fails where the selected MoE backend has no FP8-activation kernel for a layer, when a model's routed experts are not MXFP4, when the model pins another activation precision (Kimi-K3 on Hopper Marlin), or when the layer's SwiGLU is unclamped (the W4A8 FC2 scale relies on the clamp). |
| `--draft-moe-backend` | MoE backend for the speculative decoding draft model. |
| `--all2all-backend` | MoE all-to-all backend. |
| `--deepep-mode` | DeepEP mode: `auto`, `normal`, or `low_latency`. `auto` uses `low_latency` for decode batches and `normal` for prefill batches. `normal` reads its per-expert receive counts on the host, so it forces eager execution and disables CUDA graphs. |
| `--sampling-backend` | Sampling backend: `greedy`, `flashinfer`, `flashinfer_full`, `triton`, `triton_full`, or `sonic` (vendored [sonic-sampler](https://github.com/tachyontrails/sonic-sampler) kernels: one fused Triton pipeline per step; a request with no `top_k`, `top_p` or `min_p` samples its whole vocabulary (each vocabulary block keeps its best logit plus the request's Gumbel noise), the others select among the top-128 candidates; bf16 logits ranked at bf16 resolution, fp32 logits sampled exactly; under TP with a vocab-parallel LM head each rank selects its vocabulary shard's top-128 and only those are gathered, instead of whole logit rows; kernel configs from a table measured on Blackwell, no startup tuning; see the `--sampling-backend` help for its memory cost). |
| `--disable-deepseek-v41-token-blacklist` | Allow DeepSeek V4.1 to generate BOS, PAD, and image control/placeholder token IDs `0, 2, 129262..129264`; these are masked by default. |

Set backend choices explicitly in production. `auto` is useful for bring-up, but
explicit values make benchmark comparisons and regressions easier to reason
about.

LongCat-Flash computes top-k routing in the model to handle its zero experts.
Its MoE layers require a backend that accepts precomputed expert IDs and weights,
and request `swiglu` for their gated SiLU activation. These requirements apply to
both unquantized and block-FP8 expert layers, including when selecting
`--moe-backend flashinfer_trtllm` on Blackwell.

A LongCat layer runs two dense MLPs and one MoE off the same attention output.
Its rows follow the dense comm pattern. When the MoE pattern differs
(attention TP equal to the dense TP but not to the MoE TP x EP width, as under
attention DP with `--enable-expert-parallel`), the layer re-gathers the MoE
output into the dense layout. TokenSpeed rejects `--enable-allreduce-fusion`
for that layout.

When `--dp-sampling` is enabled, the logits processor owns the per-forward
logits layout decision and carries the resulting plan to the sampling backend
with the logits output.

## Reasoning and tool calling

| Parameter | Purpose |
| --- | --- |
| `--reasoning-parser` | Parser for extracting reasoning content from model outputs (handled by the smg gateway). The engine also uses its single-token block markers to emit cumulative `reasoning_tokens` in output batches, independently of `--grammar-backend`, and to enforce a request's `thinking_budget` (see below), which needs `--grammar-backend xgrammar`; parsers without known markers report zero. |
| `--tool-call-parser` | Parser for OpenAI-compatible tool-call payloads (handled by the smg gateway). |

### Thinking budget

A request's `thinking_budget` bounds how many tokens its reasoning block may
hold. The engine reads it from the request's sampling parameters: the Dynamo
frontend carries it as `thinking_budget` or `nvext.max_thinking_tokens`, and a
gateway whose request schema has no such field cannot pass it on, the block then
staying unbounded. It needs `--reasoning-parser` with known single-token block
markers (for example `longcat_xml`) and `--grammar-backend xgrammar`, and applies
only when
the prompt ends inside an open block, that is, when the last marker in the
prompt is the opening marker (a chat template run with thinking on). Once the
block holds `thinking_budget` tokens, the only token the next position may take
is the closing marker, and the answer follows. A budget of 0 closes the block at
the first token. The model may close the block earlier, or leave it through a
token that implicitly ends it (DeepSeek V4.1's tool-block opener); the budget
then has nothing left to enforce.

The closing marker is an ordinary sampled token, enforced through the grammar
bitmask: speculative verify, the accepted frontier and the request's token
history see no rewritten token. The count depends only on the prompt and the
committed output, so it holds the same whether or not a prefix was cached and
on either role of a disaggregated deployment.

A budget can be combined with `json_schema`. The reasoning block is then held to
the budget inside the same structural tag that makes the schema wait for the
block, so one grammar carries both. Each distinct budget value compiles and
caches its own grammar for a given schema.

A request whose prompt does not end inside an open block, or that runs on a
server whose parser has no known single-token markers, carries a budget the
engine has nothing to bound, and runs as if it had none. On an open block these
are refused as the request's error (HTTP 400):

- a negative budget (refused on any prompt);
- a budget when the server runs with `--grammar-backend none`, because the
  budget rides the grammar bitmask;
- a budget together with `regex`, `ebnf` or `structural_tag`, or with a
  json_object response or a `json_schema` that is not valid JSON: these
  constrain the reply from its first token, the reasoning block included.

Common reasoning parser values include `kimi_k25`, `base`, `qwen3`,
`deepseek_r1`, `deepseek_v31`, and `deepseek_v41`. Common tool-call parser values include
`kimik2`, `qwen`, `deepseek_v4`, `json`, and `passthrough`. The SMG gateway
validates the parser names, so use the values accepted by the bundled
`tokenspeed-smg` package.

When neither parser is named and the model family has no parser defaults,
`ts serve` passes `--reasoning-parser passthrough` to the gateway, unless the
model's `tokenizer_config.json` declares a `response_template` and no other
`--tokenizer` is given: `ts serve` then passes `--parser symphony`,
`--reasoning-parser hf`, and `--tool-call-parser hf` so the bundled
`tokenspeed-smg` gateway selects both parsers from that template. Naming any
parser option keeps its existing behavior.

## Speculative decoding

| Parameter | Purpose |
| --- | --- |
| `--speculative-config` | JSON speculative decoding configuration. |
| `--speculative-algorithm` | Speculative algorithm, such as `EAGLE3`, `EAGLE4`, `MTP`, `DFLASH`, `DSPARK`, or `DUMMY`. `DUMMY` generates deterministic candidates without a draft checkpoint; it tests target multi-token verification, not draft-model quality. Set `--speculative-num-draft-tokens` above 1 and do not pass a draft model path. |
| `--speculative-draft-model-path` | Draft model path or repo ID. |
| `--speculative-draft-model-revision` | Branch, tag, or commit of a draft in its own repo. Defaults to the repo's default branch. A draft inside the target checkpoint uses `--revision`. |
| `--speculative-draft-model-quantization` | Draft model quantization. Defaults to `unquant`. |
| `--speculative-draft-lm-head-quantization {none,fp8_weight_only}` | Qwen3.8 MTP: `fp8_weight_only` makes a copy of the target's 16-bit LM head with E4M3 rows and one FP32 scale per vocabulary row at startup (allocated with the draft's weights, counted before the KV-cache budget; releasing `weights` releases it), and the draft steps project through it (`gemm.mv_fp8_weight`, half the bytes of the BF16 head); the target's verify keeps the BF16 head, so target outputs are unchanged. A draft numerics change: it can change acceptance, refused under `--numerics rl-bitwise` and `--model-update-config`. `none` (default) shares the target's head. |
| `--speculative-draft-moe-quantization {none,mxfp4}` | Qwen3.8 MTP: `mxfp4` quantizes the draft layer's BF16 routed experts to MXFP4 while they load, with the target's AMD Quark scheme (E8M0 scales from the group amax rounded to E2M1's mantissa, round-half-even codes; a serialized Quark expert re-quantizes to the same bits), so the draft runs the target's MXFP4 MoE kernels; the draft's other modules stay BF16. A draft numerics change, refused under `--numerics rl-bitwise`, `--model-update-config` and `--decode-monokernel`. `none` (default) keeps them BF16. |
| `--speculative-num-steps` | Number of draft model steps. Defaults to `3`. |
| `--speculative-num-draft-tokens` | Number of draft tokens. Defaults to `--speculative-num-steps + 1`; required for draft trees. |
| `--synthetic-acceptance-length` | Benchmark-only mean emitted tokens per speculative verification, including the guaranteed target token. Unset disables it. |
| `--speculative-eagle-topk` | Children each draft node expands to per step. Defaults to `1` (a chain); above 1 the draft is a tree. |
| `--enable-speculative-sampling` | Draft-prob rejection sampling for the chain drafters, EAGLE-Harness trees and chains, and `DFLASH` (base or DFlash2 draft, see below). Off by default. |
| `--enable-draft-forward-batch-invariant` | Make a `DFLASH` draft's rows independent of the batch they run in: its decode attention folds a row's keys in index order and its context K\|V write uses a batch-invariant GEMM plan and takes the per-layer path in every round (the stacked fused write is off). Needs `--numerics rl-bitwise` (refused under `auto`, where the draft's other GEMMs are not batch-invariant) and a batch-invariant `gemm.mm` leaf with BF16 output, which the kernel tree does not provide (its gfx950 leaf writes FP32), so a provider from outside the tree is required on every platform; without one the launch stops when the draft is built. Supported and verified only for a DFLASH GQA draft whose layers all use a sliding window, unquantized, with a drafter attention backend of `mha` or `triton` (the only decode kernel declaring batch invariance is Triton's, so a pin to `fa3`, `fa4` or `flashinfer` fails); any other draft or backend (for example `trtllm`) fails at startup. Off by default, also under `--numerics rl-bitwise`. See [Draft forward batch invariance](../design/numerics.md#draft-forward-batch-invariance---enable-draft-forward-batch-invariant). |
| `--speculative-rejection-sample-method` | Verify rule, named as vLLM's `rejection_sample_method`: `standard` (default, token-wise), `block` (block verification; see [Block verification](#block-verification-experimental)) or `synthetic` (set by `--synthetic-acceptance-length`). |
| `--spec-reject-draft-prob-threshold` | With `--enable-speculative-sampling`, recorded draft probabilities above this value mark a request with no proposal yet and always reject. Defaults to `2.0`; must lie within `[1.0, 2**20]`. No effect on `DFLASH` with a DFlash2 draft, which records a sparse `q`. |
| `--eagle3-layers-to-capture` | Target layers whose hidden states feed an `EAGLE3` or `EAGLE4` draft. A target whose forward returns no layer taps (for example Qwen3, Qwen3-MoE or DeepSeek V4.1) refuses these drafts and `DFLASH` at startup. |
| `--speculative-exec-mode` | `EAGLE4` drafting (see below): `-1` (default) static chains and trees, `0` EAGLE-Harness dynamic chains and trees, `1` the same for evaluation runs, `2` measures the EAGLE-Harness cost data. |
| `--speculative-data-path` | EAGLE-Harness run directory: the cost data exec modes 0 and 1 read, which exec mode 2 writes. |
| `--speculative-compute-intensity` | EAGLE-Harness policy tier: `high_intensity` (default) or `low_intensity` for trees, `chain_intensity` for chains (`--speculative-eagle-topk 1`). |
| `--speculative-chain-width-table` | EAGLE-Harness chains in exec modes 0 and 1: `MIN_BS:WIDTH,...` fixes the verify width of rounds with at least `MIN_BS` live requests. `off` (default) lets the confidence rule decide every round. |
| `--disable-replay-ssm` | Stage every verify position's recurrent state instead of replaying the accepted tokens. ReplaySSM is on by default for supported Qwen GDN and Nemotron-H Mamba2 targets; `--enable-replay-ssm` is accepted as a deprecated no-op. |

Prefer `--speculative-config` for recipe-style launches because it keeps method,
draft model, and token count together.

### Draft graph overlap

Where the configuration supports it (an MTP greedy chain of at least two steps
on NVIDIA decode graphs with DP1/PP1 and a draft model that declares support;
today the Qwen4-Exp MTP head), the decode graph releases the execution stream
after its first draft step, so the verified-state commit, output copies and the
next round's metadata refresh run beside the rest of the draft chain. Rank 0
logs whether it is on. `TOKENSPEED_DRAFT_GRAPH_OVERLAP=0` turns it off; `=1`
requires it and fails at startup when the configuration does not support it.
See [the design note](../design/unified_path.md#whole-graph-draft-overlap).

### Synthetic acceptance length

The greedy and sonic sampling backends accept it, and the flashinfer backend
only over sampled drafts (`--enable-speculative-sampling`). Speculative
decoding must be enabled, and `--dp-sampling`, `--enable-output-logprobs`,
and draft trees are rejected at startup, as are the other sampling backends.
On the greedy backend, token selection is always argmax, so stochastic sampling
and penalties do not apply there; use unconstrained greedy requests
(`temperature: 0`) with it.

Use `--synthetic-acceptance-length L` to benchmark speculative execution at a
fixed mean acceptance length (AL). AL includes the guaranteed target token,
so `1 <= L <= --speculative-num-draft-tokens` (the verify width). AL `1`
rejects every draft; AL equal to the verify width accepts every draft. A
fractional AL emits either `floor(L)` or `ceil(L)` tokens per verification,
with probability `L - floor(L)` of the larger length. For example, AL `2.6`
accepts one draft token on 40% of steps and two on 60%, plus a target token.

The draft and target models and the normal verification kernel still execute.
The verification result is then overridden with synthetic acceptance before
committing tokens and updating request state, preserving verification overhead.
The override copies the forced draft prefix and selects the existing target
argmax at the cutoff, in one launch. It adds no second verification or
target-resampling pass.
**Do not use generated text for correctness or accuracy evaluation.** Request
termination can truncate the last verification's output.

Either spelling below configures three draft slots (verify width four) and
AL `2.6`:

```bash
--sampling-backend greedy --speculative-algorithm MTP --speculative-num-steps 3 --synthetic-acceptance-length 2.6
--sampling-backend greedy --speculative-config '{"method":"mtp","num_speculative_tokens":3,"synthetic_acceptance_length":2.6}'
```

Conflicting values between the flag and JSON configuration are rejected.
The value must be finite and speculative decoding must be enabled.
It selects the `synthetic` rejection method. The greedy and sonic backends
accept it; the flashinfer backend only over sampled drafts
(`--enable-speculative-sampling`); see
[Block verification](#block-verification-experimental). On sonic the token at
the cutoff is the target's draw there, taken from the candidates the verify
kernel already selected: a greedy request's argmax, otherwise the draw sonic
makes past a fully accepted window, with the same per-request noise.
For block drafters with implicit widths, the upper bound is checked against
the checkpoint's resolved verify width when the sampler is initialized.

`EAGLE3` and `MTP` drafts are chains by default: `--speculative-num-draft-tokens`
must equal `--speculative-num-steps + 1`. With `--speculative-eagle-topk` above 1
they draft a tree instead, and `--speculative-num-draft-tokens` is its node
budget (root included). Set it explicitly: topk 1..16, steps 1..10,
`(steps - 1) * topk` lane slots within the node budget, and at most 64 nodes. Trees need the `trtllm`
attention backends (`trtllm_mla` or `tokenspeed_mla` for MLA models) and the `greedy`, `triton`, `flashinfer` or `sonic` sampling backend; see
[draft-tree speculation](../design/tree-speculation.md) for the full scope.

`MTP` serves two head shapes under one flag. An Eagle-like head (one MTP
layer chained on its own hidden, such as DeepSeek NextN) runs the Eagle chain.
A multi-depth head (one distinct depth layer per draft step over the same
window, such as Inkling, or an out-of-tree draft registered for the multi-depth
drafter) runs every depth `0..--speculative-num-steps-1` each round, so the
draft checkpoint needs at least that many depths. Both shapes run under
attention data parallelism (idle ranks mirror the depth loop with empty
forwards) and with PD layerwise transfer
(`--disaggregation-layerwise-interval`), where the draft's per-depth cache
planes become ready together after the drafter's run. Known PD limitation
of the multi-depth head: the PD transfer does not carry the drafter's
cross-round stash (the last `k-1` committed tokens and their target hiddens
per request) with the KV, so for up to `k-1` decode rounds after a request
lands on the decode node the draft rewrites prompt-tail draft-KV positions
from an unfilled stash. Draft acceptance may dip for those rounds.
Verification stays exact. Shipping the stash with the bootstrap payload is a
planned follow-up.

### EAGLE-4

`EAGLE4` serves an EAGLE-4 draft, whose candidate head scores a short list of
candidate tokens per draft row instead of the whole vocabulary. With the
default `--speculative-exec-mode -1` it drafts static chains and trees under
the `EAGLE3` rules above.

The draft config selects its layer's structure: `attn_norm` merges the
embedding and hidden inputs through `eh_proj`, `use_rope: false` attends
without rotary embeddings, and `enable_moe` with `moe_architecture:
nemotron_latent_relu2` routes Nemotron-H's latent MoE (without expert
parallelism). Loading refuses a draft config key or checkpoint tensor the
model does not build.

With exec mode `0`, EAGLE-Harness sizes each round on the device from
measured cost data (or, for chains, from the width table where it applies):
how deep the draft grows and how many nodes the target verifies. Measure the cost data with the exec mode `2` driver
(`python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run --help`),
then serve with `--speculative-data-path` set to its run directory and the
same draft shape, TP size, attention backends and state dtype. Exec mode
`1` serves evaluation clients that write their batch size to
`<data path>/config/benchmark_config.json`: it runs like exec mode `0`,
except that a tree round far smaller than that batch drafts only the root's
children and verifies narrowly. Harness rounds, chains included,
run on the draft-tree path and share its requirements, with these limits:

- Trees: `--speculative-eagle-topk` 2, 4 or 8 with `high_intensity` or
  `low_intensity`, at most 32 requests per rank.
- Chains: `--speculative-eagle-topk 1` with `chain_intensity`, at most 15
  steps and 16 draft tokens, and at most 512 requests per rank (256 when
  measuring). The
  confidence rule decides rounds of up to 256 requests (the cost data's
  range); `--speculative-chain-width-table` must cover larger rounds. To
  calibrate a table, `TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=N` logs rank 0's
  round counts per batch size every `N` rounds.
- `--speculative-num-steps` 2 to 32 (64 when measuring), with
  `(steps - 1) * topk` at most 128 and `1 + topk + (steps - 1) * topk^2` at
  most 1024.
- `--enable-speculative-sampling` samples harness trees and chains (not
  when measuring) and needs `--sampling-backend flashinfer`, which accepts
  them by tree rejection sampling. Static `EAGLE4` drafts do not take it.
  Its sampling kernels are NVIDIA-only: elsewhere (AMD) harness rounds
  draft greedy trees and chains, and the drafter refuses sampling at
  startup.

### Draft-prob rejection sampling

By default the chain drafters (`EAGLE3`, `MTP`) propose the argmax of their
logits and the verifier runs the target-only rule: it accepts draft `x` with
probability `p(x)`, and a rejection samples the target with `x` removed. The
served distribution is the target's `p` whatever the drafter proposed, so the
verifier needs no draft distribution. `--enable-speculative-sampling`
switches to the standard rule: each draft step samples its token from
the drafter's own distribution `q = softmax(draft logits / T)` at the
request's `temperature`
(greedy requests keep the argmax and a one-hot `q`), records `q`, and the next
round's verify accepts with `coin * q(x) < p(x)` and resamples from
`norm(relu(p - q))`. Both rules serve `p`. The draft-prob rule accepts
`1 - TV(p, q)` of the drafts, which is markedly higher than `p(argmax q)` when
requests sample at temperature. Greedy requests behave identically under both
rules. `top_k`, `top_p`, `min_p`, penalties, and `logit_bias` stay on the
verifier's side. `q` only follows the temperature.

A request admitted has no
recorded `q` for its first chain: its rows hold a sentinel above
`--spec-reject-draft-prob-threshold`, which rejects at the first draft and
samples the first token from the full target. A request a capacity
retraction suspends keeps its `q`: the recorded distributions travel in its
slot-state image and come back with the restore, so its first verify after
resuming accepts drafts exactly as the uninterrupted run would. The
sentinel is written as
`threshold + 1.0` in fp32, hence the range: below `1.0` a real probability
would read as the sentinel, and the cap keeps the `+ 1.0` representable.
Under PD disaggregation the prefill node's candidates land the same way, so
the decode node's first verify of a landed request accepts nothing.
TokenSpeed refuses the flag on the prefill role (`--disaggregation-mode
prefill`): that role never verifies a chain and its candidates ship without
`q`, so it would only allocate the distribution buffer. Pass it to the decode
role only.

Requirements: `--speculative-algorithm EAGLE3`, `MTP`, `DSPARK` (each
DSpark Markov step samples its token) or `DFLASH` (covered below),
`--speculative-eagle-topk 1`,
and `--sampling-backend flashinfer`, `flashinfer_full`, or `sonic` (`sonic`
reads `q` at its top-128 target candidates; `greedy` verifies by exact match,
the Triton backends by target-sampled exact match; neither reads the dense
`q`). The drafter switches its draft model's fused TP-sharded argmax off so
the full-vocab logits reach it, which adds the logits all-gather to every
draft step under tensor parallelism. With `sonic` sampling vocabulary shards
(the server logs `Sampled rows stay vocab-sharded`) and an MTP, EAGLE3, or
DSpark draft head spanning the target vocabulary, the draft steps stay sharded
too (`Draft steps stay vocab-sharded`; a DSpark step adds its Markov bias to
the shard of the target head's logits, unless the head scales or softcaps them): each rank samples its shard of the draft logits,
the ranks exchange a few values per request instead of the logits, every rank
draws the same token, and each records `q` over its own vocabulary columns;
its verify candidates carry that `q` through their gather. An EAGLE3 head with
a smaller hot-token vocabulary (`d2t`) still gathers its draft logits, because
its columns do not line up with the target's shards, but each rank records
`q` over its own vocabulary columns only (`Draft steps gather the hot-token
head's logits and each rank records q over its own columns`).

Known limits, kept as in the reference engine for now: a landed PD request's
first verify always rejects its shipped candidates (sentinel rows) rather than
verifying them target-only, and the verifier gathers the full `[bs, N, vocab]`
block of recorded rows per step instead of only the entries the accept test
reads. A draft step whose logits give no finite distribution (all NaN, or an
overflow) proposes a junk token and records the sentinel for that row, so
verify rejects the token and samples from the full target. It never raises a
device error.

Memory: with rank-local execution capacity B and resident capacity C,
dense recorded distributions take (C + 2) x num_draft_tokens x V x 4 bytes,
where V is the full vocabulary size or, for vocabulary-sharded Sonic, this
rank's vocabulary columns. Backends that gather dense q also allocate a
batch-ordered buffer of B_pad x num_draft_tokens x vocab_size x 4 bytes,
where B_pad is B rounded up for the backend's sampling padding; E does not
increase it. With full-vocabulary q, B_pad=B=C=80, 4 draft tokens and a
129K vocabulary, the two buffers total about 330 MB. On CUDA, when the
CUDA-graph memory reserve is on, the runtime charges both to it as startup
residue, out of the
KV-cache budget. Otherwise they come out of the `--gpu-memory-utilization`
headroom.

#### DFLASH with a base draft

A base `DFLASH` draft (no candidate selector) proposes a whole block from one
forward. Under the flag it samples every block row from the target head's
distribution `q = softmax(logits / T)` at the request's temperature and records
that dense `q`, as the step drafters do; verify then runs the same draft-prob
rule (`coin * q(x) < p(x)`, residual `norm(relu(p - q))`), so the served
distribution is the target's `p`. The rows share no token dependency, so one
GEMM projects all `num_draft_tokens - 1` of them through the head, and each
row draws with its own noise offset. Greedy requests keep the argmax and a
one-hot `q`. The verifier is one of `flashinfer`, `flashinfer_full` or `sonic`;
`triton` reads only the DFlash2 `q` below, so the pairing is refused when the
server loads the draft.

Both rules serve `p`, so the flag changes the acceptance rate and not the
distribution. The draft-prob rule accepts `1 - TV(p, q)` of the drafts and the
target-only rule `p(argmax q)`; which is higher for a draft trained to be read
greedily is a measurement, not a given.

- Memory: the same dense rows as the step drafters above,
  `(max_num_seqs + 2) x num_draft_tokens x vocab_size x 4` bytes, plus the
  verifier's gather buffer. Those rows are persistent; the block's own peak is
  transient and sits in the drafting round: the one GEMM's whole-vocabulary
  logits over every block row,
  `(num_draft_tokens - 1) x batch x vocab_size x 2` bytes, which under tensor
  parallelism is the gathered vocabulary rather than this rank's shard, plus
  one `batch x vocab_size` fp32 `q` per row. A greedy block keeps only the
  shard, so expect the drafting round's logits to grow by the head's TP size
  when the flag goes on.
- No proposal: a fresh admission and a PD landing hold the sentinel, so their
  first verify rejects every draft and samples from the full target, as for the
  step drafters. `--spec-reject-draft-prob-threshold` applies. Pass the flag to
  the decode role only.
- The draft head: sampling needs the whole row, so the head's logits are
  gathered to full vocabulary rather than reduced to an argmax. Under
  `--lm-head-tp-size` with attention DP the draft already holds a rank-local
  copy of the head, so this adds no collective.

#### DFLASH with a DFlash2 draft

`DFLASH` takes the flag with a DFlash2 draft (a checkpoint with candidate
selector weights) and `--sampling-backend triton` only; a DFlash2 draft with
any other backend is refused when the server loads it. The DFlash2 walk picks
one of the selector's `K` candidates per draft step. Under the flag a sampling request draws that
candidate from `q = softmax(scores / T)` over the `K` edges out of the
previous pick, with noise keyed by the request's seed, the round and the drawn
token id, so every TP rank draws the same token. Greedy requests keep the best
edge. Requests with top-k disabled and `top_p < 1` also keep it (see the
routes below), as does a step whose scores are not finite. None of these
three records a proposal. The walk records `q` and the candidate ids per step,
which is `K` entries instead of a vocabulary row. Verify accepts draft `x` with
probability `min(1, p'(x) / q(x))` and on rejection samples from
`norm(max(p' - q, 0))`, where `p'` is the target distribution after the
request's temperature, top-k and top-p, the one the Triton backend serves.

- Memory: `q` reuses the draft-tree q tables (`RuntimeStates.future_draft_q`),
  (C + 2) x (num_draft_tokens - 1) x K x 8 bytes, where C is the rank-local
  resident capacity, plus two int32 rows of num_draft_tokens per slot. That is under 1 MB at 512 slots, 8
  draft tokens and `K = 16`. No dense per-vocab rows, no gather buffer, and
  the draft head keeps its shard-local top-K.
- No proposal: a fresh admission, a PD landing and a forced single-token
  verify record no `q`. Their drafts are checked by the target-only rule,
  which keeps a draft exactly when it equals the target's own draw at that
  position. So a landed request's first verify can still accept drafts,
  unlike the step drafters' sentinel, which always rejects.
  `--spec-reject-draft-prob-threshold` has no effect here.
- Routes: the Triton backend picks one sampling route per batch. The
  rejection rule runs on batches with no filter (top-k disabled, `top_p = 1`)
  and on batches where every request has a finite top-k, with any `top_p`.
  Under the flag those top-k batches always use the two-stage top-k kernel,
  at every row count. Batches with top-p only (top-k disabled, `top_p < 1`)
  and mixed batches (for example greedy next to no-filter requests) have no
  exact `p'` and verify every row by the target-only rule. There a sampled
  draft is kept with probability `sum(p * q)`, which can be below the greedy
  draft's `p(argmax q)`. Keep sampling parameters uniform across a batch for
  the best acceptance.

`DFLASH` and `DSPARK` are block drafters: one draft forward proposes a whole
block instead of one token per step, so their two token counts are coupled.
`--speculative-num-draft-tokens` is the verify width -- one anchor row plus one
row per drafted token -- and `--speculative-num-steps` must be one less. The
draft checkpoint's `block_size` fixes both, and startup rejects a mismatch
rather than silently drafting a wrong-width block. The two families
spell that `block_size` differently:

- DSpark checkpoints store the drafted token count, so `block_size`
  (`dspark_block_size` on same-checkpoint DSpark) equals
  `--speculative-num-steps`. `block_size: 8` wants `--speculative-num-steps 8
  --speculative-num-draft-tokens 9`.
- DFlash and DFlash2 checkpoints store the verify width, so `block_size` equals
  `--speculative-num-steps + 1`. `block_size: 8` wants
  `--speculative-num-steps 7 --speculative-num-draft-tokens 8`.

A checkpoint that declares no `block_size` leaves both flags as given.

A checkpoint whose architecture is `DFlash2DraftModel` uses the same `DFLASH`
launch method. TokenSpeed selects its grouped-convolution and candidate-selector
runtime from the checkpoint architecture, so you need no separate algorithm
flag. Draft proposals greedily follow the selector's transition-conditioned
path. One Triton kernel per verify step walks it. The target's verification
step applies a request's `temperature`, `top_k`, and `top_p`, never the
proposal, so the served distribution is the target's whatever the drafter
proposed.
`DFlash2BeamDraftModel`, Beam's drafter, is a DFlash2 drafter as well.

On a prefill server with `--pipeline-parallel-size > 1`, TokenSpeed accepts
speculation for `MTP` and `DSPARK` only. The drafter runs on the last stage,
the only stage that samples. It writes the candidate block the remote decode
carries to the decode server, which verifies it as usual. `DSPARK` also
produces its draft context across stages and keeps requiring attention CP = 1
and matching dense/attention TP groups. An `MTP` (NextN) draft reads only the
last stage's final hidden states: the other stages build and load no draft
model at all, and the NextN checkpoint must ship its `embed_tokens` weight
because the target embedding lives on the first stage. `DFLASH` and `EAGLE3`
read target taps from several stages, and TokenSpeed rejects them on a
pipeline. The runtime decides layerwise transfer
(`--disaggregation-layerwise-interval`) per stage: stages before the last own
no draft cache and always allow it. The last stage allows it exactly when the
same drafter would on a single-stage server (the `Mtp` and EAGLE-style
drafters enqueue every depth's KV write inside their run, so they finalize
layerwise; startup still rejects a drafter class without that guarantee
there).

A block drafter writes its KV at the target's cache locations, so it shares the
target's page table: the prefix granularity is the target cache recipe's and
the draft follows it. Any sliding window the draft checkpoint declares is an
attention mask that the draft's own layers apply, never a cache-retention policy
of its own. Only the backends that forward that mask to their kernels can serve such a
draft: `mla` and `tokenspeed_mla` (`gluon` on AMD) for MLA drafts, and
`mha`/`fa3`/`fa4`/`triton`/`flashinfer`/`trtllm_mha` for GQA drafts. Startup
rejects any other `--drafter-attention-backend` rather than quietly widening
the draft's attention to the full history.

Use `--attention-backend mha` and `--drafter-attention-backend mha` for
standard or grouped-query attention in the target and draft, respectively.

## PD transport

Mooncake KV transfer selects `ascend_direct` on Ascend NPU and `rdma` on
GPU platforms. Install a Mooncake build that supports the selected transport
and provides the TokenSpeed C entry points in `libtokenspeed_transfer_engine.so`,
including `ts_mooncake_write_pages` for page transfers.
Both Prefill and Decode engines select their transport from the detected
platform. Startup settings pass this protocol to the Rust transfer peer,
which keeps it when recreating a session after a memory resume. Every PD
timeout rejects a negative, malformed (non-integer, non-finite, or empty), or
out-of-range value at startup rather than clamping it to zero or falling back
to the default. The heartbeat settings are the exception: the interval is
parsed as a float (so 2.5 is kept) and raised to at least 2 seconds, and the
max-failure count is raised to at least 1.

Upgrade Prefill and Decode nodes together: cache registrations now carry a
separate cache identity in a ninth frame, and requests name that identity.
Older peers without this field are incompatible. Each Decode cache resume
gets a new identity even if its transport IP and port are reused. The sender
refreshes cached remote memory keys on address reuse without changing the
public address used by EPD.

### Stalled transfers and pinned pages

A Prefill rank sends a chunk's KV through synchronous native calls on a
transfer worker (one per destination, or per layerwise interval), sharded by
destination. Those calls have no timeout of their own, so a transport that
never returns from one would silently lose that worker, the request's
retirement and every cancellation acknowledgment the rank owes for it, while
the destinations that worker shards with queue behind it.
`TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT` (seconds, default 300) bounds one
write task, once its worker holds the cache sender, through creating or
registering the engine, the copy calls and releasing the engine; each copy
call that returns restarts the budget, and waiting for another writer to
replace the shared sender is not part of the task. Past it the rank logs
`ts_prefill_write_stalled` and exports how many
writes are stalled in `tokenspeed:kv_transfer_stalled_writes`. This code
cannot bound the task itself; a Mooncake build may impose its own transfer
timeout, and a failure below it stays invisible here. Zero disables the bound;
a negative value is rejected at startup. A Prefill rank whose cancellation
acknowledgment is still withheld also names the side that blocks it at `warn`
(`ts_prefill_cancellation_withheld`, once per room per reason per stall
interval), so both peers' logs line up on the room. A cancellation naming no
cache this rank knows about (registered, pending or rejected) cannot be
acknowledged at all: it logs `ts_prefill_cancellation_unroutable` at `error`,
throttled once per stall interval (unknown rooms share one throttle slot so
the map stays bounded), and the room's pages stay pinned.
A write that failed before submitting anything (creating or registering its
engine, or validating its arguments before the batch's first native call) does
not withhold the room's cancellation: this failure leaves nothing for a fence
to retire, though the room's other queued writes still do.

A Decode rank releases a failed receive's destination pages only when every
Prefill target acknowledged the cancellation, or when a revocation with a real
write fence retired them; deregistration fences remote writes on `rdma` only,
and a revocation that failed, could not start, or hung leaves the same state
there. A failed deregistration unfences only the rooms whose manifests named
the engine it left registered; rooms registered under a later engine can still
be retired by a later revocation. On `ascend_direct` a room whose cancellation
is never acknowledged can therefore never be reused, and the rank keeps
refusing cache release, weight replacement and sleep. `TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT` (seconds; unset is
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` plus 600, so 900 at the default
waiting timeout) bounds how long such a room may wait for the first
acknowledgment from each of its targets: a room whose targets are still
acknowledging keeps resetting its clock (a target's first acknowledgment
restarts it; retransmissions add nothing), while traffic on other rooms does
not. Past the bound the rank exports
`tokenspeed:kv_transfer_pinned_rooms` (0 while the bound is off); it logs
`ts_decode_pinned_pages` with the rooms only when no fence can retire them, so
a revocation still running inside its own budget delays that log by its
remaining budget — unless an earlier attempt failed to install a fence and no
later one has replaced the transport, in which case the rooms are logged until
one does. A revocation whose native calls never return is bounded by
the same value even when no room is left: it logs
`ts_decode_revocation_hung` and exports
`tokenspeed:kv_transfer_hung_revocations`. Zero disables both bounds and
leaves such pages pinned for the process lifetime, unless the separate opt-in
`TOKENSPEED_UNSAFE_RETIREMENT_TIMEOUT_SECS` makes the Prefill rank acknowledge
the room (it is not a write fence, and never applies to a write that unwound);
negative values are rejected at startup, and on `rdma` a nonzero bound must exceed
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` (rejected at startup otherwise).
The protocol and the per-room clock are described in
`docs/design/event-loop.md` ("PD receive revocation" and "PD unreclaimable
pages").

Neither bound stops the rank: tokenspeed reports the condition and keeps
serving. Withdrawing or restarting the instance is the supervisor's decision,
weighing the gauges above together: on `rdma` the pinned gauge can be nonzero
while a revocation that may still retire the rooms is running, so restarting
on the first nonzero sample can end a rank that is about to finish its fence.
Enable the Prometheus reporter
(`--enable-metrics --metrics-reporters prometheus`) wherever a supervisor acts
on them, because with metrics disabled the only evidence left is the
throttled events. A restart ends **every rank of the launcher's rank
tree**, not only the affected one, and is a writer fence only as far as the
driver drops outstanding remote writes when the process exits, which the
transport contracts do not promise. Until a supervisor acts, a pinned room
keeps the rank from releasing its cache, so sleep and weight replacement stay
refused.

### Decode receive capacity

On a decode node, --disaggregation-decode-extra-slots adds shared resident
request slots per attention DP rank. If omitted, it defaults to max-num-seqs
divided by the attention DP size (integer division). Prefill, fused and
encode nodes default to zero and reject positive values. Explicit values
are preserved; zero disables the extra capacity.

If the rank-local execution limit is B = max-num-seqs // attention DP size
and the extra count is E, the resident pool has C = B + E real request rows.
By default, E=B and C=2B. For example, max-num-seqs=48 with two attention DP
ranks gives B=24, E=24 and C=48 on each rank. Setting E=16 instead gives
C=40. TP replicas use the same rank-local limits.

The E=B default enables the extra capacity even when the flag is omitted.
It targets workloads where a performant execution batch leaves KV headroom,
such as long-input, short-output agent traffic: receiving and ready requests
can overlap that batch. It does not guarantee a full batch when prefill
supplies too little ready work.

Extra slots increase residency, not KV memory. Receiving, ready and decoding
requests share the same LCM KV pool; E has no separate KV partition. The
execution batch, CUDA graph ladder and single-forward scratch remain sized
by B. Request-indexed persistent state grows with C, which can leave less
GPU memory for the KV arena. The capacity model also charges C residents'
working sets, including state slots, tails and protected windows. Depending
on the model and cache layout, this can reduce the reported token capacity
for the same arena. Receiving all C requests at their maximum context length
is not guaranteed.

A ready request that waits for an execution permit is a time-to-first-token
cost, not a decode cost. The decode role's first-token boundary is its first
local decode output, so the wait measured by
`tokenspeed:decode_ready_wait_seconds` and RequestStats `decode_wait_ms`
falls inside `ttft_ms` and outside the `decode_tps` / TPOT window. Compare
TPOT across different E values together with those waits and the
`num_decode_ready_waiting_reqs` gauge.

For a concrete capacity-model example, fix B=32 and 4,096 usable LCM blocks
on a D rank. Use one full-history group with 64-token pages and one State
group, both with one child block per LCM block; prefix caching and
speculation are disabled, decode width and overlap depth are both 1, and
the context limit is 65,536. The model charges ceil(T/64)+C history pages
and 2C State blocks for a concurrent token budget T:

| Capacity-model example | Explicit E=0 | Default E=B |
|---|---:|---:|
| Resident requests C | 32 | 64 |
| Physical request rows, including null and padding | 34 | 66 |
| Usable LCM blocks | 4,096 | 4,096 |
| Maximum concurrent token budget T | 256,000 | 249,856 |

The token budget decreases by 6,144 (2.4%) in this example, with the same
arena and execution limit. These are sizing-model results, not GPU benchmark
measurements; they exclude the additional persistent tensors' memory cost.
Other cache layouts have different costs.

Use an explicit extra count when measuring the feature. Set E=0 at startup
to retain C=B; shrinking a live request pool is not supported. A request
keeps its original slot when reception completes and waits for an execution
permit before its first decode. The default snapshot request limit also
grows to C; an explicit positive limit is preserved. See
[Retraction snapshot pool](#retraction-snapshot-pool) for its Host-memory
cost and independent image-storage limits.

This change requires matching TokenSpeed runtime and native components, even
when E=0. Do not mix runtime or scheduler builds from before this API change
with builds that include it. For source deployments, rebuild and install
tokenspeed-engine and any standalone tokenspeed-scheduler from the same
revision as the Python runtime. The serving host uses the scheduler embedded
in tokenspeed-engine; upgrading the standalone scheduler wheel alone does
not update that embedded copy.

### P/D admission

`--disaggregation-decode-allocation-policy` sets what a request's Decode
allocation gates on a prefill server; the other roles refuse the flag.
`early`, the default, admits the prefill once every Decode rank of the request
has allocated its destination, so the KV can stream layer by layer during the
forward. `early` is deprecated: it will be removed once `deferred` supports
the layouts that still need it. `deferred` (experimental) defers the Decode
allocation until the prefill server holds every page of the prompt: it
computes the prompt without waiting for the allocation and holds only its KV
transfer, and a computed prompt keeps its pages until the destination is
allocated. `deferred` requires attention TP 1, `--kv-parallel-size 1`,
`--pipeline-parallel-size 1`, no `--enable-external-encoder`, an explicit
`--disaggregation-layerwise-interval 0` and a model without multimodal input
(or `--language-model-only`); anything else is refused at startup.

Under `deferred`, computed prompts waiting for their destination hold
prefill pages. New prompts are admitted meanwhile as under `early`, so on a
tight prefill pool smaller prompts that keep fitting can delay a larger one.

The two servers keep one order under `deferred`: a request takes every page
it needs on the prefill server before its Decode server allocates its
destination, so neither holds pages the other waits for. The Decode server
announces each request independently of prefill admission. The prefill server
can compute before that announcement and tells the Decode server when the
request's last chunk is admitted; only then may the Decode server allocate.
An announcement arriving later receives this notice immediately. The Decode
server's scheduler sees every request whose notice arrived and chooses among
them as it chooses among the requests of `early` prefill servers. Every Decode
server of a prefill server that runs `deferred` must understand the
announcement: an older one sends its manifest unannounced and fails each
request at once.

On the Decode server, an admission that reaches the remote prefill before its
route has attached has nowhere to send its manifest. That room fails instead
of recording an admission no Prefill rank can serve: the request ends with
`PdFailed` (the scheduler does not retry it), and the Decode log carries
`event=ts_decode_admission_without_route`.

`TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT` (120 s by default) bounds what a
request waits for from its Decode server on the prefill server. Under
`deferred`, the clock starts when the request holds all its prompt pages,
whether or not Decode has announced it. The request fails if the destination
is not allocated within that timeout. On the Decode server
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` bounds the wait for the prefill
server's notice, which covers the prefill server's queue and computation, and
then again the wait for the allocation. A negative value is rejected at
startup; zero expires every wait at once.

Known limits. With a tight prefill pool `deferred` is slower than `early` even
when every Decode server is healthy: prompts wait for destinations with their
pages. The prefill server computes requests without waiting for Decode,
whether or not that server announces or allocates. A Decode server that does
not allocate keeps its computed prompts' pages on the prefill server until each fails, one
timeout after it held its pages, and prompts for other Decode servers wait for
those pages meanwhile. Before a request holds all prompt pages, only its
Decode server's waiting timeout bounds the wait. If that server is gone,
the prefill-side timeout starts once the request holds its
pages. A computed prompt waiting for its destination publishes its last chunk
to the prefix cache only with its transfer, so a prompt with the same prefix
admitted meanwhile computes that chunk again. On a Decode server that is full,
later smaller requests can be allocated ahead of a larger one, whose prompt
keeps its pages on the prefill server until it is allocated or one of the two
timeouts fails it. If a prefill server stops after its notice, the Decode
server fails the request at its waiting timeout; pages it had already
allocated go back only when the prefill ranks acknowledge the cancellation,
which a dead prefill process never does, as under `early`.

### Failed Decode receive retirement

After a receive fails or is cancelled, its destination KV pages stay pinned
until every writer acknowledges cancellation or the transport establishes a
remote-write fence. A request error alone does not permit reuse. RDMA can
revoke a registration; TCP cannot currently provide that guarantee when a
Prefill process dies before acknowledging.

Decode servers may set `--disaggregation-retirement-timeout SECONDS` to fail
the engine if a cancelled receive remains unfenced for that long. The deadline
starts at cancellation/failure, not at request arrival. It never releases
unfenced pages, and every member of the attention replica agrees to fail.
The existing launcher cleans up the engine's ranks; an external supervisor
must restart that complete engine. Other requests on that engine can fail
as well, so configure routing/retry and restart budgets together. If relying
on RDMA revocation first, allow more time than
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` plus transport cleanup.

Omitting this option preserves the existing wait-for-fence behavior. It does
not change fused or Prefill serving, normal request timeouts or successful
cancellation. A `ts_decode_retirement_timeout` error identifies this recovery
cause; it is not a successful cancellation acknowledgement.

## Observability

| Parameter | Purpose |
| --- | --- |
| `--log-level` | Engine logging threshold for Python, the Rust host and the C++ scheduler. Python `critical`/`fatal` maps to Rust `error`, its highest severity. Explicit `TS_HOST_LOG` and `SPDLOG_LEVEL` settings override their native writers. |
| `--enable-async-logging` | Write Rust host and default Python root logs on background threads. Defaults to off; `--no-enable-async-logging` explicitly selects synchronous output. |
| `--ttft-trace-sampling-percentage` | Percentage of PD rooms to trace through their first engine output (0–100, default 0). |
| `--enable-log-request-stats`, `--enable-request-time-stats-logging` | Log a one-line per-request performance summary on finish/abort (see below). |
| `--enable-metrics` | Enable the selected metrics reporters. |
| `--metrics-reporters` | Select `prometheus` or an installed metric output; repeat for multiple. Defaults to `prometheus`. |
| `--metrics-reporter-config` | JSON file mapping external reporter names to their settings. See [metric output plugins](../metrics-plugins.md). |
| `--metrics-port` | Port for the engine's `/metrics` HTTP endpoint. Defaults to an automatically allocated free port (logged at startup). |
| `--metrics-host` | Bind host for the `/metrics` endpoint. Defaults to `--host`. |
| `--decode-log-interval` | Decode batch log interval. |
| `--kv-events-config` | JSON config for KV cache mutation events. Set `enable_kv_cache_events` and a publisher such as `zmq` to publish device prefix-cache stores and removals. |
| `--otlp-traces-endpoint` | OTLP/HTTP traces endpoint (a collector's `/v1/traces`, Jaeger, Langfuse). Each finished request exports one span built from its lifecycle timestamps. |
| `--trace-sample-ratio` | The share of requests the OTLP endpoint traces (0..1). 0, the default, disables tracing. |

Every `--decode-log-interval` decode rounds the scheduler's representative rank
prints one `Decode batch.` line: `#running-req`, `avg_seq_len` (the mean of
prompt plus generated tokens over the running requests, so a step's attention
cost can be read alongside its batch size), device page usage, the generation
throughput accumulated since the previous line, `avg_accept_len` /
`accept_rate` under speculative decoding, and `#queue-req`. Every field is a
host-side scheduler counter. The line adds no GPU synchronization.

Logging is synchronous by default. With `--enable-async-logging`, the Rust
host's `tracing` output and the default Python root logger each use a queue
of at most 8,192 records. A background thread owns writes and flushes, so
an occasional slow write to a distributed file system or collector does
not hold the thread emitting the log. When a queue fills, new records are
dropped without writing a synchronous overflow warning. This removes output
stalls from the serving thread; it does not increase the sink's throughput.

The host explicitly drains Python logs on both normal and error returns,
before notifying the launcher of a failure; it does not rely on Python
interpreter finalization. Python cleanup waits up to five seconds, and the
Rust appender also performs a bounded, best-effort drain on exit. A sink
that remains blocked through shutdown can lose pending records.

Colorful Python loggers retain their direct handlers. Custom handlers remain
under `TOKENSPEED_LOGGING_CONFIG_PATH` control: combining that variable with
`--enable-async-logging` is rejected. Configure asynchronous handlers in the
custom file, or use the default configuration with this flag.

`#queue-req` counts requests admitted to the scheduler but not yet running.
On a PD engine that includes requests still bootstrapping with the peer —
on the prefill role, waiting for the decode side to allocate their KV pages —
which the `#req-state(bootstrap/prefill/remote-prefill/decode/pd-pinned)`
suffix also lists on its own. The Prometheus waiting gauge and the router
load snapshot report the scheduler's narrower waiting count, without the
bootstrapping share. Under
`--disaggregation-decode-allocation-policy deferred` a prefill request
bootstraps only until the prefill server admits it, which does not wait for
the decode allocation; a computed prompt then stays in the `prefill` share
until its destination is allocated and its transfer starts
([P/D admission](#pd-admission)).

`tokenspeed:request_queue_time_seconds` is the Prometheus per-request
queue-wait histogram (`--enable-metrics`): the wall time from a request's
submission to the scheduler's waiting queue to its first dispatch into a
forward batch, observed once per request. The enqueue point is submission —
frontend and IPC wait are not included, and neither are the waits
that precede submission: a structured-output request's grammar-compile wait
(readiness gates submission), a pause admission hold, and an EPD embedding
wait all stay out of the sample. A request preempted by capacity retraction
re-enters the queue without recording a second sample. Under prefill/decode
disaggregation each node records its own leg: the prefill node's sample spans
its queue admission to the prefill batch, the decode node's its own admission
to the decode batch. Bucket boundaries span 0.3 s to 7680 s.

Set `TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS=1` to log each speculative verify
step's committed widths and accepted draft-token counts. This reads the
already-synchronized CPU result and does not add a GPU synchronization, but it
is intentionally verbose. Enable it only while debugging. For
decode-only batches it also logs the anchor, draft candidates, target verify
tokens, and their position-wise matches.

Set `TOKENSPEED_VALIDATE_PAGE_IDS=1` to check every page ID in each forward's
block tables against its cache group's page range before the forward runs.
The structural checks (cache groups, dtype, shape, rows) always run; the scan
reads every ID of every scheduled row, which at long contexts costs as much as
the rest of the forward thread's table packing, so it is off by default.
Enable it while debugging a page-table fault. The model executor reads it once
at startup. Prefill-graph capture scans the tables it builds either way.

To send observations to another monitoring system, install and select a
[metric output plugin](../metrics-plugins.md). Selecting only external outputs
does not start a Prometheus endpoint.

### Prometheus metrics

With `--enable-metrics` and the `prometheus` reporter, every engine rank on a
node writes its metrics to a node-local `PROMETHEUS_MULTIPROC_DIR`, and the
node's launcher process aggregates and serves them as `GET /metrics` in
Prometheus text format. Scrape it at
`http://<metrics-host>:<metrics-port>/metrics`; the bound address is logged at
startup. Scrape traffic shares nothing with the request path — a bind failure
degrades to an error log and serving continues.

Where the endpoint lives depends on the launch mode:

- **Single node / `ts serve`**: the engine's launcher process serves
  `/metrics` on `--metrics-port` (an allocated free port if unset). `ts serve` pins this
  port itself and prints `engine metrics available at http://...` once ready.
  The gateway's own router metrics are separate: smg serves them on its
  `--prometheus-port`, which `ts serve` also allocates per launch.
- **Multi-node**: every node's launcher serves its own node's `/metrics` the
  same way. Scrape every node — the multiprocess directory is node-local, so
  no single endpoint covers the whole cluster.

### Request metrics

The engine exports the scheduler's view of a request: the queue wait above
(`tokenspeed:request_queue_time_seconds`), the running, waiting, and inflight
gauges, and the preemption and abort counters. Latency from the client's side
(time to first token, inter-token latency, end-to-end latency) and the
per-request finish counts are the frontend's: under `ts serve`, SMG's router
metrics on its `--prometheus-port`.

`tokenspeed:num_requests_running` counts the rank's running batch: local
prefill forwards, prompts whose prefill is done (about to decode on a fused
rank, or awaiting the PD transfer on a prefill rank), and decode rows. On a
decode rank it includes requests whose KV has landed but that are waiting
for an execution permit; it excludes `RemotePrefilling` requests waiting
for the prefill peer's KV. With extra resident slots, this gauge can exceed
the execution batch limit. The decode batch line's #running-req remains
the actual number of rows dispatched.
`tokenspeed:num_requests_inflight` counts every request the rank admitted and
has not finished, including the scheduler's waiting and retracted requests and
the PD states the batch excludes — a decode rank's `RemotePrefilling` and
`PdTransferring` requests wait for the prefill node's KV and take no batch row.
On a PD decode rank the inflight gauge therefore exceeds the running gauge while
prompts wait for transfer. The inflight gauge also includes unadmitted work,
so it does not measure request-slot occupancy.

Three additional rank-local gauges expose the decode capacity split:

| Metric | Meaning |
| --- | --- |
| tokenspeed:num_requests_resident | Requests holding a request-pool slot, bounded by B + E. Includes slots still held while a finished request's work drains. |
| tokenspeed:num_active_decode_slots | Execution permits held by requests or their in-flight work, bounded by B. Includes permits reserved for restore and permits awaiting the final forward result. |
| tokenspeed:num_decode_ready_waiting_reqs | Resident requests whose KV is ready but that have no execution permit. |

The decode line reports these as #slots(resident/active-decode/ready-waiting).
For B=36 and E=128, sustained resident=164 proves the resident pool is full;
active-decode=36 proves the execution permits are occupied. Use the actual
batch row count and throughput alongside these counters: draining or
restoring work can hold a permit without dispatching a row that round.

Ready-waiting counts only resident PrefillDone requests waiting for their
first decode. It excludes Retracted requests whose snapshots are on Host,
as well as Restoring and Finishing requests. On PD nodes,
tokenspeed:num_retracted_queue_reqs tracks Retracted and Restoring requests
separately.

The rank-local histogram tokenspeed:decode_ready_wait_seconds measures E-queue
wait from the decode host observing complete prefill KV arrival to the first
decode forward dispatch. It records once per request, including requests that
dispatch immediately, and excludes requests cancelled or finished before decode.
This wait is inside the decode role's time to first token and outside its
decode time.
It excludes prefill computation and KV transfer; dispatch is the host boundary,
not a GPU kernel start timestamp. The 0.1-second bucket measures how many observed
waits meet a 100 ms target. Requests still waiting have no histogram observation
yet; read it alongside tokenspeed:num_decode_ready_waiting_reqs.

The decode role splits that PD wait into its own gauges.
`tokenspeed:num_decode_kv_wait_reqs` counts `RemotePrefilling` requests: the
prefill peer is working, this rank already holds their destination pages, and
nothing here is schedulable until the bootstrap token arrives.
`tokenspeed:num_decode_prealloc_queue_reqs` counts the earlier wait for the peer
to connect; when the prefill server runs `deferred` it also counts
the requests waiting for that server's notice (its queueing and computation).
`tokenspeed:num_decode_transfer_queue_reqs` counts requests whose
pages a transfer still pins, including requests that already ended (aborted or
failed) and are only waiting for the transport to report stopped; it is a
resource count, not a queue depth. The transfer gauge is a superset of
`num_decode_kv_wait_reqs`: every waiting request's destination pages are pinned
by its inbound transfer, so do not add the two. Use `num_decode_kv_wait_reqs`
for "waiting for KV", and `num_requests_inflight` for the rank's total held
requests.
`tokenspeed:num_requests_waiting` is the scheduler's narrower waiting queue,
without the PD bootstrapping share (see `#queue-req` above). All of these carry
the `dp_rank` label and are per scheduler rank.

The scheduler process exports `tokenspeed:num_preemptions_total`: requests
preempted by a capacity retraction — suspended
with their pages imaged to the Host snapshot pool (they resume by restore;
nothing is recomputed) to free Device pages for a blocked admission. One
increment per retraction victim, counted from the plan's snapshot-store ops;
forced retractions from `--debug-force-retraction-interval` count too. A
retraction whose victim cannot be imaged aborts it instead — those are
`tokenspeed:num_capacity_aborted_requests`, never preemptions. A forced
retraction's victim refused after its pages were published is aborted and
counts there too.

### OTLP tracing

`--otlp-traces-endpoint` exports one span per request to an OTLP/HTTP
receiver, assembled at the request's release from the same timestamps the
stats line prints — the serving loop never blocks on it, a full export
queue drops spans and counts them, and `--trace-sample-ratio` bounds the
share. A request that names a continual-prompting session
(`session_params.id`) carries it as the `session.id` attribute, so a
tracing UI groups one conversation's requests under the session. Trace ids derive from the request id, so a span, its `Req: … Finish!`
line and its Prometheus samples cross-reference. The span carries the GenAI
attribute conventions (`gen_ai.request.model`, prompt and completion tokens,
finish reason) plus the cached prompt tokens and preemption counts, with the
lifecycle points as time-stamped events. See
[the tracing design](../design/tracing.md).

### Request lifecycle logs

Search the engine logs for a request ID to follow it across roles. For example,
`rg -F 'chatcmpl-019ef6b7' prefill.log decode.log` finds both sides of a
disaggregated request when the frontend uses the same ID. The PD events also
carry `bootstrap_room` to correlate peers that use different request IDs.

| Event | When it appears | Fields besides `rid` |
| --- | --- | --- |
| `ts_request_accepted` | The engine registers the request. | Role, session ID when present, input tokens and effective maximum new tokens |
| `ts_prefill_kv_transfer_queued` | A prefill rank queues the final KV chunk for a data transfer. | Bootstrap room, rank, token range `[start_idx, end_idx)` and block count across cache groups |
| `ts_decode_kv_transfer_success` | The decode replica confirms receipt of KV and the bootstrap token. | Bootstrap room, rank, cached tokens and output token count |
| `ts_decode_kv_transfer_failed` | The decode replica confirms transfer failure. | Bootstrap room (also retained as `room` for compatibility), rank and failure reason when available |
| `ts_request_finished` | The engine releases the request or refuses it at admission. | Role, prompt, cached and completion token counts, finish and abort reasons, `e2e_latency_s` when the frontend supplied a creation time, and optional `request_stats` |

These events are enabled for every request at the default INFO log level, with
WARN for a failed transfer. They are independent of the request-stats flag and
TTFT sampling percentage.
Request admission and completion use the same logging ranks as the per-request
stats. Each PD role records its own completion time. Ingress refusals have a
finish event only. A duplicate-ID refusal logs a finish event for the rejected
submission with an abort reason; the original request with that ID remains live
and emits its own finish event later.

Logging uses synchronous writers by default. `--enable-async-logging` moves
Rust and Python root logger writes to bounded background queues; C++ scheduler
logs still write synchronously. Formatting and queueing cost CPU time, and full
asynchronous queues can drop records.

For a first successful prefill admission, set `TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS=1`
to include the Device and Host contributions to the prefix hit in
`[PrefixCacheDiagnostic]`. Their sum is the resumed token count.
`host_gain_tokens` measures the extra reusable prefix beyond a device-only match.
At DEBUG, the native client logs the chosen engine and routing policy by request
ID. Scheduler diagnostics (`SPDLOG_LEVEL=debug`) report restore and decode
preallocation waits, and link L3 prefetch queries, reads and timeouts to the request ID.

### Sampled PD first-output logs

Set `--ttft-trace-sampling-percentage 1` on both roles to select approximately
1% of rooms. The selection uses the CRC32 of the decimal bootstrap room,
modulo 1000, with a threshold of ten times the percentage. A frontend owner
records a selected request once, even when several token batches stream out.
Pair the JSON records using `endpoint` and `room` within the same time window.
The sampling percentage defaults to 0 (disabled); 100 selects all PD rooms.
These INFO summaries do not require `--enable-log-request-stats`, which
independently adds RequestStats to the request's finish log.
When sampled summaries and event-loop DEBUG logging are disabled, these records
add no remote-prefill batch reads. When both are enabled, they share one read.

| INFO record | Boundary | Measurements |
| --- | --- | --- |
| `TTFTBootstrap` | The prefill replica agrees the room is bootstrapped | Engine registration to bootstrap agreement |
| `TTFTBreakdown` on Prefill | First engine output or terminal release | Bootstrap, admission to first dispatch after bootstrap, prompt execution, transfer observation and output preparation |
| `TTFTBreakdown` on Decode | First engine output or terminal release | Bootstrap, KV landing after bootstrap, and landing to output (including a wait for a decode execution permit) |

Prefill holds its first output until the KV transfer completes. Its normal
breakdown therefore includes `transfer_observe` and `output_pack`; producing
the bootstrap token alone does not emit the breakdown.

Schema `ts-engine-v1` measures local `phases_ms` and `engine_elapsed_ms` on a
monotonic clock. `first_dispatch_ms` is relative to engine registration.
`milestones_ms` records registration, scheduler submission, bootstrap agreement,
decode landing admission, the first forward plan, first dispatch, prompt
completion, transfer observation and output preparation on that same clock.
Unreached milestones are null. The first plan precedes attention-DP agreement;
dispatch is the enqueue boundary, not the forward thread starting execution.
Registration follows transport receipt, replica relay and basic ingress
validation. `output_prepared` is the timestamp taken at the start of summary
construction, before the streamed output is built. Thus `output_pack` and
`output_after_landing` do not measure complete output encoding or delivery.
For a terminal release without an output, this endpoint is the release summary.

On P, all prefill chunks contribute to `prefill`; only the last chunk records
`prompt_done`. On a streaming D request, KV and the bootstrap token record
`transfer_done`; the summary normally waits for the next local decode commit.
A request ended by the bootstrap token completes without that decode, and a
non-streaming request waits until completion to prepare its output.
`output_prepared` is this sampled summary's boundary. The role metrics'
`first_token` is the first local decode output, stamped at the first decode
commit, so it does not wait for a non-streaming flush.

On P, `admission` splits into `ready_to_plan` and `plan_to_dispatch`. On D,
`transfer_observe` splits into `remote_admission` and `admission_to_landing`.
The latter includes forward-thread waiting, page preparation, manifest delivery,
P execution and transfer; it is not a pure network duration. `landing_to_plan`
and `plan_to_dispatch` further split the wait before the first decode.
`registration_to_submit` and `submit_to_bootstrap` split `bootstrap` on both
roles. These detail fields overlap their parent phases; do not add both levels.

For short diagnostic runs, `TS_HOST_LOG=info,ts_pd::decode=debug,ts_pd::prefill=debug,_host::data_plane=debug`
also reports D route lookup, manifest queueing, P manifest receipt and validation,
and the forward thread's Execute queue duration. Correlate Execute records by
their request IDs and manifest records by room and cache incarnation within the
same deployment and time window. A queued manifest is not yet delivered.
The D route and connection durations are cumulative from connection setup;
route resolution may use a cached route. P accepts a complete bootstrap only
after all expected manifests arrive. Execute queue time ends when the forward
thread dequeues the plan, before dependency waits, metadata work or GPU execution.

`total_ms` starts at the caller-supplied `created_time` when available and ends
at the same summary boundary. It may include time before Rust registration;
`created_time` is not necessarily the gateway's HTTP arrival time. Unreached
phases and an unavailable creation time are JSON null. Gateway output processing
and delivery to the HTTP client occur after this measurement.

### Per-request stats

`--enable-log-request-stats` adds a `request_stats` field to the existing
`ts_request_finished` event for registered requests. There is one finish log
record per completion. The field retains the `Req: <rid> Finish! RequestStats(...)`
text, including the speculative acceptance average as `acc_len`. With the flag
off, the finish event still appears without detailed stats. The scheduler derives
the stats from host-side timestamps and counters, adding no GPU synchronization;
formatting and writing the log still have a CPU cost. Example `request_stats` value:

```
Req: chatcmpl-019ef6b7 Finish! RequestStats(status='finished', reason='stop', prompt_tokens=28684, cache_tokens=832, output_tokens=33, cache_hit_rate=0.029, queue_ms=13.8, prefill_ms=15.8, decode_wait_ms=0.0, ttft_ms=42.1, total_ms=58.0, preempt_ms=0.0, preempt_count=0, decode_tps=2012.6, acc_len=None, acc_rate=None, recv_ts=1782255696.726, commit_ts=1782255696.74, finish_ts=1782255696.784)
```

| Field | Meaning |
| --- | --- |
| `status` / `reason` | `finished` vs `aborted`; finish-reason type (`stop`/`length`/`abort`). |
| `prompt_tokens` / `cache_tokens` / `output_tokens` | Prompt tokens, prefix-cache-hit tokens, generated tokens. |
| `cache_hit_rate` | `cache_tokens / prompt_tokens` (0–1). |
| `queue_ms` | Request-supplied `created_time` → first dispatch into a forward batch. Includes time before Rust registration; differs from the submitted → dispatch metrics histogram. |
| `prefill_ms` | Scheduled → prefill complete. Always `0` on a decode node, whose prompt is prefilled on the prefill node. |
| `decode_wait_ms` | Decode nodes only: KV (with the bootstrap token) landed → first decode batch dispatch. `0` elsewhere. This wait is inside `ttft_ms` and outside the decode window. |
| `ttft_ms` | Request-supplied `created_time` → this role's first output token. On a decode node the endpoint is the first local decode output, or the bootstrap token when that token ends the request; the remote bootstrap token's landing only starts `decode_wait_ms`, so a wait for a decode execution permit is included. |
| `total_ms` | Request-supplied `created_time` → finished/aborted. |
| `preempt_ms` / `preempt_count` | Wall-clock this request's decode was delayed by prefilling other requests, and the number of such interruptions. Host-side best-effort. |
| `decode_tps` | Decode throughput (generated tokens / decode window). On a decode node the window starts at the first local decode output, so queue, prefill and the decode admission wait are excluded. The bootstrap token and the first local token are delivered together, so the metric counts one zero interval: it is the client-observed average, not the local decode step rate. |
| `acc_len` / `acc_rate` | Spec-decode acceptance length and rate (`None` when speculative decoding is off). |
| `recv_ts` / `commit_ts` / `finish_ts` | Absolute epoch timestamps for request-supplied creation / first dispatch / finish. `recv_ts` is copied from `created_time`, not stamped by the Rust transport. |

### KV cache events

KV cache events publish reusable prefix-cache mutations from the live C++
scheduler path, on two media: the GPU cache (no medium) and, with Host L2
(`--enable-kvstore`), the pinned Host cache (medium `CPU_PINNED`). The
scheduler caches block hash lineage on prefix-cache nodes, so publishing a
stored block uses the parent node's cached hash instead of rebuilding the full
ancestor prefix.

Each medium's stream is prefix-closed for a router that continues a GPU match
into the Host tier: a GPU block is stored once its parent is stored on the
GPU, and a Host block once its parent is stored on either medium. A block on
both media is stored on each. Under `--kvstore-write-policy write_back`, a
block the GPU evicts is reported `BlockRemoved` on the GPU and, once its copy
lands, `BlockStored` on the Host. A Host block read from L3 for a prefix this
engine never published carries no tokens to describe it and publishes
nothing.

Example:

```bash
--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv-events"}'
```

The ZMQ publisher sends three frames: topic bytes, an 8-byte big-endian sequence
number, and a msgpack payload. The payload is an array-like `KVEventBatch`:

```python
[timestamp, [["BlockStored", [block_hash, ...], parent_hash, token_ids, block_size, None, medium]], attn_dp_rank]
[timestamp, [["BlockRemoved", [block_hash, ...], medium]], attn_dp_rank]
```

This is vLLM's layout: the `None` is `lora_id`, and `medium` is `None` for
the GPU cache, `"CPU_PINNED"` for the Host cache, or `"DISK"` for the Disk
tier. Each `BlockStored` or `BlockRemoved` event may carry multiple block
hashes (for `BlockStored`, `block_hashes` forms a linear `parent -> child`
chain whose first block's parent is `parent_hash`, and `token_ids` is the
concatenated token list across those blocks).

With attention data parallelism, each attention DP rank publishes on an offset
port from the configured endpoint.

By default, the publisher coalesces single-round `BlockStored` linear
`parent -> child` chains and contiguous same-medium `BlockRemoved` runs into
multi-block wire events without adding cross-round batching delay, preserving
phase boundaries and cross-medium parent-first / leaf-first ordering.
`TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS` sets the maximum blocks per merged
wire event (default `128`, valid range `0..=1024`). Subscribers that assume
one block per event can roll back to byte-identical single-block payloads by
setting `TOKENSPEED_KV_EVENT_COALESCE_MAX_BLOCKS=1` (or `0`). Malformed or
out-of-range values fail startup.

### PD KV transfer metrics

In a PD-disaggregated deployment (`--disaggregation-mode prefill` /
`decode`), both engine roles record KV cache transfer metrics when metrics
are enabled (`--enable-metrics --metrics-reporters prometheus`). All carry
the `model_name` and `app_key` labels; the four gauges a supervisor acts on
also carry `rank`, because a node runs many ranks and a merged series would
not say which one is degraded:

| Metric | Type | Meaning |
| --- | --- | --- |
| `tokenspeed:kv_transfer_latency_seconds` | Histogram | Wall time of one KV transfer send to a peer (the copy calls; addressing or releasing the engine is excluded), recorded on the prefill node (one sample per peer per transferred chunk — per layerwise interval in layerwise mode, except an interval with nothing for that peer; buckets span 1 ms to 60 s). |
| `tokenspeed:kv_transfer_timeouts_total` | Counter | Transfers that timed out, with a bounded `stage` label: `bootstrapping` (prefill never received the cache manifest; `TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT`), `waiting_for_admission` (decode never published its manifest; `TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT`) or `waiting_for_input` (decode never received the transfer-done signal; `TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT`). |
| `tokenspeed:kv_transfer_failures_total` | Counter | Transfers aborted on failure: send failures on the prefill node, and rooms failed on prefill-node loss (heartbeat) on the decode node. Timeouts are counted separately. |
| `tokenspeed:kv_transfer_stalled_writes` | Gauge | Write tasks in flight on a prefill rank past `TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT`: a task covers creating or registering an engine, the copy calls and releasing the engine once its worker holds the cache sender, each copy call that returns restarts its budget, and queueing for another writer's sender replacement is excluded. Each one's room cannot retire until the task returns. Carries `rank`. A supervisor withdraws or restarts the instance on it. |
| `tokenspeed:kv_transfer_pinned_rooms` | Gauge | Decode rooms whose cancellation has gone `TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT` without a new acknowledgment since the later of the room's failure and its first cancellation attempt, or since the first acknowledgment from each Prefill target, whatever else the rank served. Counted on every transport, including while a revocation could still fence; `ts_decode_pinned_pages` logs the rooms only when no fence can retire them. Carries `rank`. A supervisor acts on it, weighing a revocation that may still retire the rooms (see "Stalled transfers and pinned pages"). |
| `tokenspeed:kv_transfer_hung_revocations` | Gauge | `1` while a Decode rank's transfer-engine revocation has outlived `TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT`: no room connects and the cache cannot be released until it finishes. Carries `rank`. A supervisor acts on it. |
| `tokenspeed:kv_transfer_unreleasable` | Gauge | `1` while a Decode rank can never release its cache in this process: a replaced transfer engine kept it registered after a failed deregistration, so sleep and weight replacement stay refused. It stays `1` after every room retires, which the room-scoped gauges cannot show. Carries `rank`. |

Every prefill server states its policy ([P/D admission](#pd-admission)) in
what it registers with the bootstrap server (`decode_allocation_policy`,
served to Decode servers as `prefill_decode_allocation_policy` in `/route`).

Under `deferred`, requests enter `tokenspeed:num_requests_waiting` directly;
`tokenspeed:num_prefill_prealloc_queue_reqs` stays zero. A computed prompt waiting
for its destination counts in `tokenspeed:num_requests_running`, as one awaiting its
PD transfer does: both hold their pages and request slot.

## TokenSpeed-specific runtime knobs

These parameters are TokenSpeed-specific. They expose runtime
features directly:

- `--max-total-tokens`
- `--max-prefill-tokens`
- `--chunked-prefill-size`
- `--attn-tp-size`
- `--attn-head-tp-size`
- `--lm-head-tp-size`
- `--tp-batch-invariant`
- `--head-tp-exchange-max-rows`
- `--dense-tp-size`
- `--moe-tp-size`
- `--kvstore-*`
- `--retraction-snapshot-*`
- `--shared-l2-config`
- `--kv-events-config`
- `--mla-chunk-multiplier`
- `--disaggregation-*`
- `--comm-fusion-max-num-tokens`
- `--enable-allreduce-fusion`

### Retraction snapshot pool

A capacity retraction suspends a resident request instead of recomputing
it: the request's cache pages and its per-slot Device state are imaged to
pinned Host memory, and once Device pages are free again the image is copied
back and the request continues exactly where it stopped -- a decoding
request decodes, a mid-prompt request runs its next chunk
(`docs/design/scheduler.md` section 4). The image is split: the
retraction publishes the victim's completed prefix like a finish, its
partial last page and its live state block included, and those blocks go to
Host L2 as a stream-ordered write-back and stay pinned there until the
restore; the blocks of groups L2 never holds (a replayable sliding-window
group), a state group's input block when nothing published it (an ordinary
chunk end's output) and the slot-state blob go to the request-private pool
(`docs/design/cache-concepts.md`, "Retraction image"). The two buffers are
separate allocations of one Host cache executor and both count against its
Host-memory headroom check. The pool is independent of the KVStore: with
`--disable-kvstore` there is no L2 leg and the pool holds whole images; with
L2 it holds the unpublished blocks plus the slot-state blob.

**Sizing.** The pool is on by default on the roles that retract and sized
like the Host KVStore, in LCM blocks of the rank's transfer layout
(`python/tokenspeed/runtime/cache/l2/sizing.py`); the slot-state arena
(`--retraction-snapshot-max-requests` x blob bytes) is allocated on top.
The first rule that applies wins:

| Arguments | Pool size | Request cap (`--retraction-snapshot-max-requests` when `0`) |
|---|---|---|
| `--retraction-snapshot-host-gb G` (G > 0) | `G` GB, whole LCM blocks | Rank-local resident capacity C (B+E on decode; B on fused) |
| `--retraction-snapshot-ratio R` (R > 0) | `R` x this rank's Device LCM blocks | same |
| `--retraction-snapshot-ratio 0` | **no pool**: a capacity block aborts its victim | `0` (an explicit cap is refused) |
| neither, `--disable-kvstore` | 0.1 x this rank's Device LCM blocks (whole images) | C |
| neither, Host KVStore on | request cap x one image tail | C |

The default snapshot request cap is the rank-local resident capacity C:
B+E on decode and B on fused. An explicit positive
--retraction-snapshot-max-requests overrides this default. The cap budgets
simultaneous images independently of Host KV bytes. A retraction frees a
Device request row for another admission, so continued admissions can create
demand for more than C simultaneous images; C is a default budget, not a
guarantee that all such requests can be suspended. Raise the explicit cap
and provide enough Host space when the workload needs more.

A larger cap allocates more slot-state rows. With Host KVStore enabled and
neither snapshot size nor ratio specified, it also increases the derived
tail pool. Without Host KVStore, the default snapshot KV pool remains 0.1
of the Device KV block count; raising the row cap does not increase that
ratio. Explicit snapshot sizes and ratios remain unchanged. In every case,
both image rows and Host storage must fit.

One image tail, per cache group, is one block for a group that publishes
to Host L2 (a state group's unpublished input block; a history group's
margin for a published page L2 could not take) and a request's worst-case
pages at the context limit for a group that never publishes (a replayable
sliding-window group), folded to LCM blocks by the scheduler's
`CapacityModel`, so the pool is counted the way the scheduler later claims
it. Without the KVStore a whole image is the request's every
page, so the default is a tenth of the Device KV rather than all of it: an
on-by-default pool must stay cheap to pin (the Device KV once is hundreds of
gigabytes of pinned Host memory for a small model on a large GPU), and it
still suspends a few residents; an image that does not fit aborts its
victim. Retraction-snapshot-ratio=1 gives the snapshot KV pool the same
usable LCM-block count as Device KV; enabling the KVStore moves published
pages to Host L2. Neither setting raises the snapshot request cap. Suspending a larger set
requires enough slot-state rows and enough space for its complete images
across the snapshot pool and Host L2. A size or ratio that holds no whole
LCM block is refused, not rounded down to none. Each engine logs one line at startup with the
resolved pool (GB and LCM blocks, which rule sized it), the request cap
and arena, and whether Host L2 takes the hash-complete pages; without a
pool the line says that capacity blocks abort. The prefill and encode
roles never retract: their pool arguments are ignored with a log.

**When the image does not fit.** Host accounting stays optimistic -- no
admission gate charges a request's worst-case image -- and retraction never
waits on Host capacity or falls back to recomputation. The capacity policy
ranks only victims whose image fits (a free slot-state row and pool room for
the tail and for the hash-complete pages Host L2 does not take: which ones
it takes is planned before anything is evicted for the image, under either
write policy). When no resident fits, the scheduler **aborts the newest
retractable resident** in the same round and grants its pages to the
blocked request. The client sees the finish `{"type": "abort", "err_type":
524, "message": "Request aborted by the scheduler: <detail>"}`
(`ABORT_CODE.CapacityAbort`; the detail names the shortfall -- "snapshot
pool cannot hold the image", "Host L2 cache cannot take the image's
published pages" or "no blob slot free (max_retracted_requests=N)" -- and
the argument to raise), distinguishable from a NaN abort (523) or a transfer
failure (521), so a caller that can retry -- an RL rollout, a batch job --
resubmits; the engine counts them in
`tokenspeed:num_capacity_aborted_requests`. The two arguments therefore size
how much work may be suspended at once (with Host L2, so does
`--kvstore-size`, which takes the hash-complete pages), and exceeding them
costs an abort of one request, never latency for everyone else. With no pool
(`--retraction-snapshot-ratio 0`) nothing can be imaged, so a
capacity-blocked round aborts the newest resident instead of imaging
anyone. A forced retraction (`--debug-force-retraction-interval`) whose
image does not fit is refused and logged, and the request runs on; only a
request whose image is refused after its pages were published is aborted as
above. The scheduler's victim choice is in `docs/design/scheduler.md` section
2.

The ops ride the round's `DeviceHandle.execute` with the L2 write-backs and
load-backs (`docs/design/event-loop.md`), their ACKs the same cache poll, and
the pool arms the completion hooks like the L2 tier does. Both Host tiers are
allowed under `--kv-parallel-size > 1`: the scheduler allocates
every Host block in its Device block's residue class and each rank copies the
blocks it owns; L3 storage stays refused there. The weight-update cache flush
is refused while a request is suspended with an image, so an image of
old-weight KV is never restored under new weights.
`--debug-force-retraction-interval` exercises the path without pressure in
tests (see the flag above).

**When a lone request cannot progress.** On the fused role the scheduler's
no-progress abort fails a request like the image-fit abort above (524), with
the detail "no progress for 4096 consecutive plans ...", counted in
`tokenspeed:num_capacity_aborted_requests` too: a request no
other request holds KV pages beside, whose admission needs Device pages that
neither eviction nor lone-request compaction can free, or whose restore does
not fit even when it claims no cached page
([scheduler §1.4](../design/scheduler.md#14-what-bounds-a-single-request)),
is aborted after 4096 consecutive scheduler plans without progress (the
scheduler warns about such a stall from its 1024th plan on) instead of
waiting for good. On the prefill and decode roles of a disaggregated
deployment such a request waits behind the warning instead: a scheduler
abort would not conclude the PD transfer it has registered. A prefill
request past its first admission is not counted as stalled at all, as its
pages stay pinned for the transfer.

### Host L2 and Mooncake Store L3

Host KVStore (`--kvstore-ratio` / `--kvstore-size`) is a compact pinned
buffer under GPU cache (flat KV). `--kvstore-storage-backend mooncake`
adds Mooncake Store as L3 under that buffer:

```
GPU Device KV (L1)
  ↕ D2H / H2D
Host pinned buffer (L2 / flat KV)
  ↕ batch_put_from / batch_get_into
Mooncake Store (L3)
```

Host L2 and the retraction snapshot pool pack each group's payload independently
of Device strides. A shared Host parent fits the largest single group payload,
and each group fits as many whole children in it as possible. When that
payload is a recurrent-state checkpoint, or a replayable sliding-window page
that Host L2 never stores, the KV pages of every parent leave a gap smaller
than one page, so the parent may instead round up to a whole number of pages
of the KV group that stores the most Host bytes per token: those pages then
fill it without a gap, but every parent of the largest payload gains the same
bytes as slack. The parent rounds up only when that lowers the Host bytes per
cached token, assuming one State checkpoint per 8,192 cached tokens (a
request publishes only a few, so a prefix cache of long prompts holds far
fewer). Empty parents are available to every group, including recurrent
State; no group has reserved capacity.
Mirrored ranks must have the same Host packing; startup refuses local layouts
that would give the same Host block ID different meanings across ranks.

**Write policy.** `--kvstore-write-policy` chooses when pages of the GPU
prefix cache are copied to Host L2:

- `write_through` (the default): on the fused and prefill roles, every page
  the GPU caches is also copied to the Host, which keeps it after the GPU
  evicts the page. The decode role copies nothing then: its Host L2 holds
  retraction images only.
- `write_back`: nothing is copied when a page is cached. When the GPU
  evicts cached pages to make room for a request, or to resume a retracted
  one, it copies them to the Host in the same scheduling step, and they can
  be reused from there once the copy completes.

`write_back` lets the two tiers cache more together: the GPU and the Host
hold mostly different pages, up to about the sum of their capacities less
pages in use or in transit, where under `write_through` the Host spends its
room on a copy of what the GPU holds. Eviction trims a conversation from its
end, so the GPU keeps its beginning and the Host the rest, and a later
prompt resumes from both. The cost: a step that evicts must finish copying
the evicted pages to the Host before its forward pass can write over them,
so the copy adds to that step's time.

For hybrid models, `--prefix-cache-evict-policy gds` with explicit
`--prefix-cache-gds-prefill-cost D E` coordinates Device and Host logical
retention. It requires prefix caching after role resolution; the vision-only
`encode` role disables that cache and rejects GDS. Enabling GDS requires an
engine whose bundled scheduler supports it. Default `lru` and disabled
checkpoint options leave optional native fields unset for older engines;
explicit unsupported options fail instead of being ignored.
Under write-back it reserves necessary Host copies before releasing
Device addresses; this may copy additional history needed for a legal Host
suffix. Pure migration and duplicate removal do not advance logical eviction
watermarks. Host pressure uses the same dependency contract. Under
write-through, an optional replica may be skipped to preserve another point's
only recovery route; sources remain pinned until ACK. See
[hybrid recovery eviction](../design/cache-concepts.md#hybrid-recovery-eviction).
The default `lru` policy retains the existing retention policy. With a Disk
tier, both policies reclaim safe clean Host copies before dirty entries.

GDS with Disk additionally requires `--prefix-cache-gds-disk-read-cost A B`,
where finite `A >= 0` is cost per read block and `B > 0` is cost per aligned
byte, in the same units as the prefill coefficients. The estimate sums unique
blocks across cache groups; it does not model queue delay or SSD concurrency.
Published Disk copies preserve recovery routes and lower Host placement cost;
Disk itself keeps its existing LRU/retention policy and requires write-back L2.
Cleaning follows current Host GDS scores, with history written before State.

See the [GDS calibration tools](https://github.com/lightseekorg/tokenspeed/blob/main/test/cache_gds_calibration/README.md) for
measuring prefill and native Disk costs, fitting `D/E` and `A/B`, and validating
the coefficients before exporting configuration; native collection defaults to
the eight-case `cases_quick.json` matrix.

`write_back` runs on every role. On `--disaggregation-mode decode` the
history a decode server evicted stays reusable from its Host: a later
request's remote admission loads its Host hit, and the prefill server sends
only the rest ([RFC 0005](../rfcs/0005-runtime-pd-roles.md)). Both cached and replayable sliding-window
groups are supported. It requires Host L2,
`--pipeline-parallel-size 1`, `--query-context-parallel-size 1` and no
`--kvstore-storage-backend`, and a model with at most 64 cache groups;
startup refuses it otherwise, the group limit once the model's cache groups are
built.

Under `write_back`:

- Clearing only the GPU cache, as `POST /release_memory_occupation` does
  when it releases `kv_cache`, loses what only the GPU holds. The Host pages
  that continue a prefix only the GPU held stay in Host L2: they serve hits
  again once a request recomputes that prefix on the GPU, and otherwise leave
  through Host pressure eviction. `/flush_cache` clears both tiers under
  either policy.
- Not everything the GPU evicts reaches the Host: what a request releases
  itself, what nothing can resume from any more, and pages evicted together
  that the Host cannot fit as a whole are dropped.
- [KV cache events](#kv-cache-events) keep describing the GPU cache only,
  so a router reading them does not see the Host's share of the reusable
  cache, which `write_back` makes larger.
- Under attention TP, every rank copies its own part of what the engine
  evicts to its own Host L2 (under `--kv-parallel-size`, the pages it owns),
  and an evicted page can be reused from the Host once every rank's copy has
  completed. Where every rank holds whole pages (an MLA cache without
  `--kv-parallel-size`), the ranks copy the same bytes: attention TP then
  multiplies the copy traffic without letting the Host hold more pages.

Elsewhere on this page, "write-back" means any copy from the GPU to Host L2,
whichever policy is set, not only the copies `write_back` makes. How the
scheduler implements the two policies is in
[cache concepts](../design/cache-concepts.md#the-coordinator-layer-csrccachecoordinator)
and, for `write_back`,
[scheduler §3.1](../design/scheduler.md#31-p--prefill-worker) and, on the
fused role,
[§3.3](../design/scheduler.md#33-fused--one-engine-everything-local).

**Sizing.** `--kvstore-size` (gigabytes per rank) wins over
`--kvstore-ratio` (a multiple of this rank's Device LCM block count, 2 by
default). Host parents use compact payload geometry, so the ratio counts
parents rather than allocated bytes. Use `--kvstore-size` to request a byte
budget. A parent rounded up to whole KV pages (above) is less than one KV page
larger than the largest payload, a large share when it holds few pages: with
Qwen3.8-Flash-Next and FP8 KV it grows 4.3% at attention TP 1 and 2, 16% at
TP 4 and 39% at TP 8, where the recurrent state keeps splitting across the
ranks but the two KV heads stop at TP 2. Sizes that count parents (the
ratios and the derived retraction snapshot pool) pin that much more Host
memory; the gigabyte sizes keep their byte budget.
Every rank of a node pins its Host buffers at the same point of startup, so
each rank checks the Host L2 and the retraction snapshot pool against an
equal share of the Host memory its node has available, less
`--kvstore-host-headroom-gib` per rank (10 GiB by default).
Available means the smaller of the host's free memory and
what the process's memory cgroup still allows (its limit, `memory.max` or
`memory.high` on cgroup v2, less its usage with page cache counted as free;
the tightest limit over its cgroup and the ones above it, found through
`/proc/self/mountinfo`), so a container or a Slurm step is sized against its
own limit; the sizing warning and the refusal name which one was used.
Each buffer counts at the size its configured pinned
allocator reserves. When the CUDA/ROCm allocator supports it, the launcher sets
`pinned_max_round_threshold_mb:1024` as the default before starting the ranks.
Allocations up to 1 GiB round to a power of two; larger buffers use their
requested size.
This avoids reserving 274.88 GB for a 140 GB L2 buffer. Allocators without this
option keep their native defaults. The capability probe has a 60-second timeout.
Probe failures stop startup. Explicit thresholds and other allocator options
are preserved. To override the default, set
`PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:<MiB>` before launch;
the legacy `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` variables
take precedence, in that order. The check reads the effective allocator
settings. A `pinned_max_cached_size_mb` limit also disables rounding above
its threshold and releases those blocks when unused; it limits individual
block size, not total cached bytes. Device backends without allocator
snapshots retain the conservative power-of-two estimate.

On Linux, enable `--kvstore-release-checkpoint-cache` to ask the kernel to
reclaim clean checkpoint pages before allocating the Host cache.

A ratio size larger than a rank's share is capped to the largest whole-LCM
buffer that fits under those allocator settings beside its snapshot pool,
with one size agreed across ranks. Each rank logs the requested and capped
size. An explicit
`--kvstore-size` may lose whole LCM blocks to keep alignment padding within its
original pinned reservation, when at least one block remains. A size that still
does not fit is refused at startup, as is a share without room for a single
LCM block. Every rank must also resolve the same page counts: startup compares them across the
ranks and refuses a difference on every rank. A size in gigabytes is a
different page count wherever the ranks' LCM blocks differ in bytes, as
they usually do on pipeline stages, which store different layers, so with
`--pipeline-parallel-size > 1` size Host L2 with `--kvstore-ratio` rather
than `--kvstore-size`.

**Requirements and deployment.** L3 requires Host L2 (omit
`--disable-kvstore`) and currently supports PP=1. Cyclic KV-page sharding
(`--kv-parallel-size`) is supported when the payload is replicated within
each owner subgroup; head-partitioned payloads in a sharded group are
rejected at startup. Existing model and parallelism restrictions still apply.
Use a scheduler built from the matching runtime source.

Deploy a Mooncake master and storage providers before starting inference.
The master holds metadata; providers hold the cached bytes. Providers backed
by CPU DRAM need no GPU memory. Set `global_segment_size` to `0` in inference
workers to use those providers without mounting storage in the workers.
Reuse after inference restarts requires the master and providers to retain
the objects. `--kvstore-size` sizes each rank's Host L2, not the shared L3
capacity. Account separately for provider segments and client staging memory.
A positive `global_segment_size` mounts storage in the inference workers;
TokenSpeed divides it across attention-TP × PP ranks, using the resolved
`mapping.attn.tp_size`, so their total matches the configured size.

Pass client settings as JSON in
`--kvstore-storage-backend-extra-config`. For example, a client using a
separate DRAM provider over RDMA:

```json
{
  "master_server_address": "store.example:50051",
  "local_hostname": "10.0.0.2",
  "metadata_server": "P2PHANDSHAKE",
  "protocol": "rdma",
  "global_segment_size": 0,
  "tenant_id": "example-model",
  "async": {
    "max_operations": 32,
    "max_keys_per_operation": 256,
    "wait_timeout_ms": 2000,
    "ready_timeout_ms": 1000,
    "clear_cache_drain_timeout_ms": 500,
    "max_prefetch_tokens": 8192,
    "query_workers": 2,
    "read_workers": 2,
    "write_workers": 1
  }
}
```

Set `local_hostname` to this node's reachable address. For RDMA, validate
connectivity between all clients and providers and set `device_name` when a
specific HCA is required. The default protocol is `tcp`; choose `rdma`
explicitly. Without JSON connection settings, the client reads
`MOONCAKE_MASTER` / `MOONCAKE_CLIENT` and the other Mooncake environment
settings. `global_segment_size` defaults to 4 GiB, so explicitly set `0` for
clients that must not mount storage. The default tenant is `default`.

**Asynchronous preparation before admission.** Queries and GETs hold no
Device pages or request-pool slots. Once a GET has retired on every owner,
rows with full-length success on every owner become ordinary Host entries.
The group matcher chooses the reusable prefix, which may be shorter than
requested. A soft deadline permits local computation while native I/O keeps
its Host references until retirement. A result detached by timeout or
cancellation cannot publish data. Unknown native retirement quarantines the
buffers and blocks new L3 work in that cache generation. An accepted full-clear
recovery isolates those references and permits L3 in a fresh generation using
remaining Host and operation capacity; it never frees the unsafe buffers merely
because the clear succeeded. Valid L2 hits and ordinary computation can continue.
D2H publication and Device-source release
wait for replica copy agreement, independently of L3 PUT. The PD prefill role
can prepare L3 hits; decode receives its missing cache from the prefill peer.

The `async` object tunes this single execution path. Unspecified settings use
the following defaults; unknown options are rejected:

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_operations` | `32` | Outstanding operations, including undelivered completions, Ready holds and quarantine |
| `max_keys_per_operation` | `256` | Key limit per query, GET or PUT |
| `max_host_blocks` | `max(1, min(256, host_blocks // 2))` | Logical Host references across operations, Ready holds and quarantine; `host_blocks` is the Host pool's blocks in its densest group (the usable LCM parents times the largest packing) |
| `metadata_entries` | `max(1, host_blocks * 4)` | Limit for negative-key metadata and for backup candidates |
| `min_prefetch_tokens` | Model prefix granularity | Minimum extension beyond the local hit worth preparing |
| `max_prefetch_tokens` | `8192` | Maximum extension beyond the local hit, rather than a prompt-length limit |
| `wait_timeout_ms` | `2000` | Shared soft wait budget for query and GET |
| `ready_timeout_ms` | `1000` | Hold time for completed Host results awaiting ordinary admission |
| `clear_cache_drain_timeout_ms` | `500` | Full-clear budget for healthy outstanding L3 work to retire through normal rounds; `0` skips this wait and isolates pending work immediately |
| `query_workers` / `read_workers` / `write_workers` | `2` / `2` / `1` | Independent executor worker counts |
| `failure_threshold` / `recovery_interval_ms` | `1` / `30000` | Backend-health failure threshold and recovery-probe interval |
| `queue_high_operations` / `queue_low_operations` | `min(8, max_operations)` / high divided by two, rounded down | Queue-count admission watermarks |
| `queue_high_bytes` / `queue_low_bytes` | `268435456` / `134217728` | Queued payload-byte watermarks (256 / 128 MiB) |
| `operation_high_age_ms` / `operation_low_age_ms` | `500` / `250` | Oldest queued/running operation age watermarks |

Prefetch length is also constrained by keys, Host references and group
geometry: Full history, SWA windows and State checkpoints must fit together.
Raising `max_prefetch_tokens` alone does not guarantee a longer restore.
`max_host_blocks` is a logical-reference budget, not bytes or a per-worker
quota, and cannot exceed `host_blocks`. A hybrid model's GET holds every KV
page under the State checkpoint it restores, so a long prompt needs a budget
of at least its KV pages up to that checkpoint, plus the checkpoint. PUTs may use at most
half of the operation and Host credits, rounded down, to leave room for reads.

`clear_cache_drain_timeout_ms` accepts integers from `0` through
`(2**63 - 1) // 1000`; booleans, negative values and non-integers are rejected.
Use the same budget on all cooperating ranks. Clear decisions are agreed across
the replica and attention-DP ranks: if any rank's budget expires, all select
isolation together. An active-generation unsafe result skips healthy draining
and enters recovery directly. Setting `0` changes only the wait policy; it does
not claim native retirement or release unsafe references. This budget does not
bound the ordinary synchronous remote namespace purge RPC.

Any high watermark closes new L3 read/write admission; all observations must
reach their low watermarks before it reopens. The gate bypasses new requests'
L3 preparation and drops nonowning backup candidates. Already submitted I/O
keeps its lifetime and deadlines; completions, ordinary forward work and L2
publication continue. Pressure admission and backend health are independent.
See [asynchronous L3](../design/async-l3-cache.md) for queue and ownership
invariants. The four legacy `--kvstore-prefetch-*` arguments are removed.

**Object compatibility and maintenance.** Each packed Host CacheBlock is
one object, keyed as
`{tsl3-<sha256>}_{content_hash}|g{group}|o{page_offset}|r{object_rank}|c0`.
For replicated groups, `object_rank` is the attention-TP rank; for cyclic
page groups it is `tp_rank // shard_count`, independent of which cyclic owner
allocated the block. The literal `c0` is a reserved format field.
The namespace isolates loaded target/draft checkpoints, explicit weight
versions, packed Host layout, parallel geometry (including ordered group shard
counts for page-sharded layouts) and cache-producing runtime
choices. Different compatibility epochs start cold caches. See
[cache concepts](../design/cache-concepts.md) for the identity contract.

Host eviction leaves shared objects intact. A full clear first checks non-storage
owners, then gives healthy L3 work its configured drain budget. If it retires,
the normal clear purges the shared namespace. Otherwise recovery detaches old
storage tickets, clears local indexes and starts a fresh cache generation while
retaining every old I/O reference; this path performs no remote purge. Remaining
Host and operation credits support subsequent L2, L3 and recomputation. Repeated
unknown I/O can exhaust that retained capacity and still require a restart to
reclaim it safely. Device/PD/tier transfers and unrelated pinned owners can still
refuse clear. The normal remote purge remains a synchronous administrative RPC;
neither preparation deadlines nor the healthy-drain budget bounds it, and purge
failure prevents local clearing on that path. With L3 enabled, weight updates
require an explicit `weight_version` and a successful flush; the
metadata-only `/update_weight_version` endpoint is rejected. Independent
inference jobs sharing a namespace are outside this flush agreement.

Omitting `--kvstore-storage-backend` creates no L3 executor, workers or SDK
client. `--kvstore-storage-backend memory` selects an in-process test store;
it is separate from Mooncake's distributed DRAM mode. The engine host loads
the Mooncake store client from the `tokenspeed-mooncake` wheel's
`libmooncake_store.so` (the store's C ABI);
`TOKENSPEED_MOONCAKE_STORE_LIBRARY` names another build. CPU tests cover the
scheduler, executor and replica agreement; GPU tests cover packed-byte
D2H/PUT/GET/H2D round trips. See the
[validation scope](../design/async-l3-cache.md#initial-scope-and-validation)
for native Mooncake test requirements.

Mooncake Store is the offload backend. PD KV transfer still uses the
separate Mooncake TransferEngine (`--disaggregation-transfer-backend`).
On a host whose address is IPv6, the PD transfer engine sets `MC_USE_IPV6=1`
(unless it is already set) so Mooncake's handshake uses IPv6. The Mooncake L3
store client reads `MC_USE_IPV6` on its own when the store starts, so export
`MC_USE_IPV6=1` yourself when the L3 store runs on an IPv6 host.

### Shared L2 pool

`--shared-l2-config` joins a rank to one paged pool that every rank of a
deployment's prefill and fused instances uses in place of its Host L2: one cache index and one eviction
policy (the Host L2's), with the bytes spread over the nodes' host memory. A
prefix one rank computed is loaded by any rank on any node, straight from the
pool into its GPU cache by RDMA.

**Scope of the first version.** Prefill and fused instances with attention TP 1
(attention DP is fine), replicated cache groups (no KV sharding:
`--kv-parallel-size` above 1 is refused) and `--pipeline-parallel-size 1`. A
rank passes `--disable-kvstore`: the pool takes
the Host L2's place and the rank allocates no Host memory for it. The pool is
written when a page is published, so `--kvstore-write-policy` stays at its
default (`write_back` is refused). It cannot be combined with
`--kvstore-storage-backend` or KV offloading, and `--enable-memory-saver` is
refused: the pool's client registers the Device cache memory for RDMA once,
and nothing registers it again after a memory release and resume. Peer
prefix sharing (`--peer-prefix-port`) is refused: it needs the local Host L2
(`--enable-kvstore`), and the scheduler's configuration check refuses the
pair as well. A `DSPARK` draft that needs captured-context replay is refused,
as it is with the local Host L2: the Host tier cannot restore a
drafter-private context. Pool ranks never retract: a fused instance runs
without a retraction snapshot pool and refuses the
`--retraction-snapshot-*` and `--debug-force-retraction-interval` overrides.
`--enable-startup-requests` is refused: the flush after the startup requests
clears the rank's own caches, so their prefixes would stay in the pool.
Weight loads (`update_weights_from_distributed`, `update_weights_from_disk`,
`update_weights_from_mooncake`) and forward reloads (`reload_forward`) are
refused on a rank with a pool, with the message "a shared L2 pool holds KV of
the weights and forward the server started with; restart the ranks and clear
the pool instead": a rank is admitted by the checkpoint it loaded at start,
and the pool would go on serving KV of the old weights or the old forward.

Two services run beside the engines (`python -m
tokenspeed.runtime.cache.shared_l2`); nothing starts them for you. Start the
owner, then the providers, then the engines.

* `owner`: one per deployment. It serves the cache index and holds no bytes.
  Every flag is required. Its service runs in the engine's host extension and
  logs as a rank's host does, to stderr (`TS_HOST_LOG` sets the level).

  | Flag | Meaning |
  |---|---|
  | `--address tcp://HOST:PORT` | Where the ranks and providers reach it. There is no authentication: bind it to a cluster-internal address. |
  | `--num-providers K` | Provider processes to wait for (a node may run several). The pool is built when all `K` have joined and the first rank reports its cache geometry: the owner takes that rank's LCM block size and cuts each provider's bytes into whole blocks (a provider smaller than one block stops the pool from being built: every rank's start fails with that provider's name and both byte counts). The pool's size is fixed from then on. |
  | `--headroom-lcm-blocks H` | When fewer than `H/2` LCM blocks are empty, a write evicts back up to `H` in one pass. |
  | `--client-timeout-s S` | A rank silent for `S` seconds loses its pins and reservations, and the owner answers its next request with an error, which stops the rank's engine. A rank pings the owner whenever it has had no release or touch to send for 5 seconds; a ping fails after at most the rank's `request_timeout_ms`, and the engine's loop reads the failure at the head of its next round (an idle rank runs a round about every 10 ms). A running rank that cannot reach the owner therefore stops about 5 seconds plus its `request_timeout_ms` after the owner last heard it: keep `S` well above that, so that it stops before the owner drops its pins, and well above any pause a rank process can take (the frozen rank under *Known limits*). |
  | `--checkpoint-retention-requests R` | `--checkpoint-retention-requests` of the scheduler, counted over the lookups of every rank together, hit or miss. A rank sends one lookup for each new prompt its own GPU cache does not cover already; a prompt it covers sends none and is not counted. A rank's own default is 16 x its batch size; for the pool use about 16 x the sum of the ranks' batch sizes. `0` ranks every entry by its own last use. |
  | `--checkpoint-retention-leaf-distance D` | As the scheduler's option of that name. |

* `provider --owner-address ADDRESS --hostname HOST --device-name NICS --bytes B`: one
  or more per node, each a process hosting `B` bytes of pool memory registered
  for RDMA on the NICs it names. A provider
  announces its memory once, at start, and the owner counts every
  announcement as one provider: a provider that is started again counts as one
  more until `--num-providers` have joined, and is refused after that. The owner
  cannot tell that the earlier one's memory is gone, so restart the owner
  together with a provider.

  A provider does not bind its CPUs or memory to a NUMA node. On a node with
  several NUMA domains, run one provider per domain under `numactl` and give
  it the NICs of that domain (`cat /sys/class/infiniband/NIC/device/numa_node`),
  so that a provider's memory and the NICs that read and write it are in one
  domain. `--num-providers` counts each of these processes:

  ```bash
  numactl --cpunodebind=0 --membind=0 python -m tokenspeed.runtime.cache.shared_l2 provider \
      --owner-address tcp://HOST:PORT --hostname NODE --device-name mlx5_0,mlx5_1 --bytes B
  numactl --cpunodebind=1 --membind=1 python -m tokenspeed.runtime.cache.shared_l2 provider \
      --owner-address tcp://HOST:PORT --hostname NODE --device-name mlx5_2,mlx5_3 --bytes B
  ```

The owner keeps everything in memory, and a provider announces its memory
only when it starts: a restarted owner waits for new providers and knows none
of the ranks that joined the owner before it. **A restart of the owner is
therefore a restart of the providers and of the ranks too:** stop the ranks,
the owner and the providers, then start the owner, the providers and the
ranks again. A rank that is still running when its owner goes away stops by
itself, at its first request the owner does not answer.

A provider that is stopped or killed stops the ranks that use it: a load whose
RDMA read fails and a write whose RDMA copy fails each stop the rank's engine
and, under attention DP, its whole instance.

A rank that is stopped or restarted does not release what it holds at the
owner. The owner drops that client's pins and reservations once it has been
silent for `--client-timeout-s`, which it checks every quarter of that time.
Until then the pages they cover are not evicted. A restarted rank joins the
pool as a new client.

**Flushing.** The engine's cache flush clears a rank's Device cache and leaves
the pool as it is. To empty the pool, send the owner `clear`:

```bash
python -c "from tokenspeed.runtime.cache.shared_l2.wire import OwnerConnection as C; print(C('tcp://HOST:PORT', timeout_ms=5000).request('clear'))"
```

It answers `cleared: False` and changes nothing while a rank holds pins or
reservations. Those of a rank that is gone count until the owner has dropped
them: after stopping the ranks, `clear` succeeds within 1.25 x
`--client-timeout-s`. `request('stats')` shows the pool's counters, its
providers and how many ranks have joined.

**Sizing.** The pool is laid out as a rank's compact Host L2: one LCM block is
as large as the largest block of any cache group, a KV group packs as many
pages into a block as fit, and a State checkpoint takes one LCM block for each
State group. A pool therefore holds about `pool bytes / (State groups x LCM
block bytes)` checkpoints, less the blocks its KV pages take. A rank logs the
block size when it joins (`shared L2 client ... joined: ... LCM blocks of N
bytes`). Measured on K3 with attention DP: an LCM block of about 143 MiB and
about three LCM blocks (about 429 MiB) a checkpoint, so about 150 checkpoints
in a 64 GiB pool.

The rank's JSON names every field:

```json
{"owner_address": "tcp://HOST:PORT",
 "device_names": ["mlx5_0,mlx5_1", "mlx5_0,mlx5_1"],
 "request_timeout_ms": 2000, "join_timeout_s": 600,
 "read_workers": 4, "write_workers": 4,
 "scheduler": {"max_writes_in_flight": 4, "max_keys_per_write": 512}}
```

| Field | Meaning |
|---|---|
| `owner_address` | The owner's address. |
| `device_names` | A list: the RDMA devices of each local GPU index, as Mooncake names them. Name the fastest GPU-side NICs. |
| `request_timeout_ms` | How long a request may wait for the owner's answer, from the moment the rank sends it. A request that passes it has failed, which stops the rank's engine: set it above the longest pause the owner can have. A lookup holds the rank's scheduling until it is answered or has failed, for up to this long. |
| `join_timeout_s` | How long a starting rank waits for the pool to be ready; the rank fails to start after it. |
| `read_workers` | Threads reading one load's providers in parallel. A layer is read with one request for each provider that holds its pages, so more threads than providers are never busy. |
| `write_workers` | Threads writing newly published blocks to the pool. |
| `scheduler.max_writes_in_flight`, `scheduler.max_keys_per_write` | Writes in flight at once, and blocks in one write; Device blocks stay pinned only while their write is in flight. |

Before it plans a round, the engine's loop sends the owner one request with
the lookup of each waiting prompt that has none yet, and waits for the answer.
A prompt the pool holds no prefix of is a miss and is computed.

A write reserves pool pages for newly published blocks, copies the blocks by
RDMA and commits them. A block the owner gives no page (the pool holds it,
another rank is writing it, or the pool has no room) is skipped. A rank tells
the owner when it is done with a hit (a release) and when it reuses blocks of
its own GPU cache that the pool holds too (a touch), and pings it whenever it
has had neither to send for 5 seconds.

With `--kv-events-config`, a pool rank reports the Host entries that stand
for the pages of a hit with the Host medium (`CPU_PINNED`) for as long as it
holds the hit, although the bytes are in the pool.

A starting rank repeats its hello until the pool is ready; after the join no
request is sent twice, and a rank does not serve without its pool. Each of
these failures stops the rank's engine, as a failed forward does; under
attention DP the other ranks of the instance stop with it (they report that a
rank left the mesh):

| What fails | How |
|---|---|
| A lookup | The owner does not answer within `request_timeout_ms` (after a restart of the owner too: the rank's next request leaves on the connection to the earlier owner and is lost), answers with an error (an owner that does not know the rank answers so: it dropped the rank after `--client-timeout-s` of silence), or answers with anything but one well-formed hit for each prompt. A failed lookup is never taken for a miss. |
| A write | Its reservation or its commit is not answered within `request_timeout_ms` or is answered with an error, or its RDMA copy fails (a dead provider included). |
| A release, a touch or a ping | It is not answered within `request_timeout_ms` or is answered with an error. |
| A load of an admitted prompt | A provider died or an RDMA read failed (reported after the RDMA retries, some seconds), or a hit named a page the pool does not have (refused before any read). The forward already depends on the pages; none of its results is returned. |

The engine's loop reads a failed write, release, touch or ping at the head of
its next round, before that round plans, on an idle rank as on a serving one.

Known limits:

* An owner that is paused or unreachable for longer than `request_timeout_ms`
  stops every rank that uses the pool.
* After a restart of the owner every rank has to be restarted.
* A rank process that is frozen for longer than the owner's
  `--client-timeout-s` loses its pins and reservations at the owner. After it
  resumes, and until its next poll or request to the owner fails and stops it,
  a load may read pool pages that now hold another rank's blocks, and a write
  that was in progress may finish into pages the owner has since given to
  another rank. That rank's entry then serves wrong KV to every rank that hits
  it, until it is evicted. Nothing in the engine guards against this: keep
  `--client-timeout-s` well above any pause a rank process can take, and send
  the owner `clear` after a rank was frozen for that long.

The owner admits a rank by two checks: its cache geometry (prefix page, group
kinds and packing, LCM block bytes) and its deployment identity, the one L3
names its objects under (checkpoint, cache layout and quantization, attention
backends, runtime compatibility). The first rank sets both; a rank that
differs is refused at start.

A load reads the pool pages layer by layer, `read_workers` providers at a
time, and the forward waits per layer as for a Host L2 load. It needs GPUDirect
RDMA writes ordered for the GPU that owns the memory and CUDA stream memory
operations; a rank refuses to start on a device without either.

Not in this version: a pool that survives its owner, providers joining a
running pool, a quota per rank, one pool for several models, KV sharding and
attention TP above 1.

### Peer prefix sharing

`--peer-prefix-port PORT` lets replicas reuse each other's cached prefixes
(design: [RFC 0004](../rfcs/0004-peer-prefix-sharing.md)). A request the
router sends with a holder (`peer_holder`, the holder's `host:port`) asks
that replica how much of its prompt it caches, in its GPU or Host cache, and
reads those pages over RDMA (Mooncake TransferEngine, one-sided READ) into
its own GPU cache instead of computing them. Every replica serves its own
cache the same way. If the holder does not answer, or a read fails, the
request computes the prefix itself.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--peer-prefix-port` | off | One public peer control port per node, shared by its attention-DP ranks. |
| `--peer-prefix-host` | detected | The host others reach the endpoint at. Rank zero is named `host:PORT` and rank `r > 0` is named `host:PORT/r`, and a holder hint must name it exactly so. |
| `--peer-prefix-answer-timeout-ms` | 50 | How long a request waits for each of the holder's answers (lookup, pin, release). |
| `--peer-prefix-min-fetch-tokens` | 256 | The fewest tokens past the local prefix hit worth reading from a peer. |
| `--peer-prefix-landing-tier` | required | `device` reads the prefix into the GPU pages the request's admission allocates, which wait out the transfer; `host` reads it into Host blocks before the admission, which then takes it as a Host hit, at the cost of Host capacity and one host-to-device copy ([RFC 0006](../rfcs/0006-disk-tier.md)). |

Peer sharing requires prefix caching. Prefill and fused workers also require
Host L2 (`--enable-kvstore`). A Decode worker receives its prompt through
the [PD path](../rfcs/0005-runtime-pd-roles.md) and offers the prompt and
generated tokens to subsequent Prefill requests. With Host L2 enabled, use
`--kvstore-write-policy write_back` to retain pages evicted from Device.

A TP1/KVP1 Decode worker can serve device-resident prefixes with
`--disable-kvstore --peer-prefix-landing-tier device` and a configured
`--peer-prefix-port`. Omit the Host write-back policy in this mode. A
TP8/KVP8 Prefill worker can read the resident history, including draft cache
fields. Once the Decode worker evicts those pages, it cannot serve them.

Peer sharing is refused with
`--kvstore-storage-backend`, `--pipeline-parallel-size > 1`,
`--query-context-parallel-size > 1`. KV-page sharding
requires the [sharded peer protocol](../rfcs/0004-peer-prefix-sharing.md).
RDMA devices come from `--disaggregation-ib-device`. Replicas read
each other within one namespace when their configured model and draft revisions,
cache layout and numerical settings are compatible. Deploy the same weights on
all peers and identify each generation with the same `--weight-version`. At
startup, rank 0 warns if the version is left at its default and any loaded target
or draft revision is unpinned. Live peers trust the configured versions.
A flushed weight update must name its `weight_version`,
which moves the namespace, as it does for L3.

With `--enable-memory-saver`, the supported configuration is Ascend Prefill
or Decode with a single member per replica (attention TP1/KVP1), Device
landing and local cache tiers. It uses a model recipe with a transferable
cache ABI, DFlash draft retention, target weight discard and an explicit
weight version with the WeightStore updater. After releasing Peer KV, call
`resume_scheduler` after restoring all memory regions on both P/D endpoints.
Separate calls to restore KV and graph memory leave scheduler dispatch paused.

### Local Disk tier

`--disk-tier-paths DIR [DIR ...]` caches prefixes on the node's local SSD
below Host L2 (design: [RFC 0006](../rfcs/0006-disk-tier.md)). Each rank keeps
one file in one of the directories, sized by `--disk-tier-size-gb`. Host L2
writes the entries the GPU evicted into it in the background, and a prompt
whose prefix only the file holds waits while it is read back into Host, then
is admitted as a Host hit. The file is recreated empty at every start: its
contents never outlive the process. The directories must be on a file system
that supports `O_DIRECT` (XFS or ext4, not tmpfs).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--disk-tier-paths` | off | One directory per drive; ranks spread over them. |
| `--disk-tier-size-gb` | — | The file's size per rank, in gigabytes. |
| `--disk-tier-io` | required | `io_uring`, or `psync` (a thread pool calling `pread`/`pwrite`) where io_uring is unavailable. |
| `--disk-tier-write-mbps` | required | The MB per second each rank may write: the SSD's endurance budget. Reads are never throttled and go first. |
| `--disk-tier-config` | — | A JSON object of the tuning keys below. |

| `--disk-tier-config` key | Default | Meaning |
| --- | --- | --- |
| `queue_depth` | 32 | Requests in flight on the drive; with `psync`, threads. |
| `write_queue_depth` | 8 | Of those, at most this many writes. |
| `max_io_bytes` | 4194304 | Longer ranges are issued as several requests; a multiple of 4096. |
| `max_operations` | 16 | Disk operations in flight, reads and writes. Cleaning writes are capped at `max(1, max_operations / 4)` concurrent operations, and one operation is reserved for reads when `max_operations > 1`. |
| `max_blocks_per_operation` | 4096 | Blocks one operation moves. |
| `host_blocks_fraction` | 0.25 | The share of Host L2 blocks Disk operations may hold at once. |
| `write_host_blocks_fraction` | 0.5 | Of those, the share writes may hold. |
| `max_queued_cleanings` | 65536 | Host entries waiting to be written; past it the oldest are skipped. |
| `min_prefetch_tokens` | 256 | The fewest tokens past the local hit worth a read. |
| `wait_timeout_ms` | 10000 | How long a prompt waits for its read before it runs from the local hit. |
| `ready_timeout_ms` | 5000 | How long a finished read is held for its prompt. |
| `push_ring_mb` | 512 | With `--peer-prefix-port`, the staging memory a peer push reads Disk blocks into, rounded up to whole blocks. |
| `min_clean_tokens` | 0 | Minimum prefix branch length (in tokens) required to clean a Host tip to Disk when the branch length is known; `0` disables the length filter. |
| `require_reuse_for_cleaning` | false | When `true`, skip cleaning Host tips that were never reused after initial publication. |

The Disk tier needs `--kvstore-write-policy write_back` and prefix caching,
and is refused with `--kvstore-storage-backend` and
`--pipeline-parallel-size > 1`. With it, every Host block is padded to a
multiple of 4096 bytes so each one moves in one direct I/O. With peer prefix
sharing, a replica serves the prefixes its Disk tier holds too: it pushes
them into the reader's landing, reading each block into a staging ring and
writing it over RDMA as soon as it is read. A cache flush or
weight update waits up to 30 s for the Disk operations in flight to finish,
and fails if one does not.

With `--enable-metrics`, every rank exports the tier's state. The
scheduler's counts are the same on every rank of a replica; do not sum them
across TP ranks.

| Metric | Labels | Meaning |
| --- | --- | --- |
| `tokenspeed:disk_scheduler_resources` | `resource` | `disk_blocks`, `free_disk_parents`, `operations`, `held_host_blocks`, `queued_cleanings`, `waiting_requests`, `ready_requests`. |
| `tokenspeed:disk_blocks_total` | `direction`, `result` | Blocks written or read (`success`), failed (`failure`), or Host entries never written (`write`, `skipped`). |
| `tokenspeed:disk_read_expirations_total` | `phase` | Reads a prompt stopped waiting for (`waiting`), or did not take in time (`ready`). |
| `tokenspeed:disk_io_bytes_total` | `direction` | Bytes this rank moved to and from its file. |
| `tokenspeed:disk_io_queued_bytes` | `state` | `queued_read`, `queued_write` (including what waits for the write budget) and `inflight` bytes. |
| `tokenspeed:disk_io_failed_jobs_total` | | Executor jobs that failed on this rank. |
| `tokenspeed:disk_job_seconds` | `direction`, `stage`, `outcome` | Each Disk operation's executor job on this rank: `queued` until its first request reached the kernel (behind reads, other jobs and the write budget), and `total` until it reported. |

A `/start_profile` trace shows each Disk operation on a `Disk read` or
`Disk write` row from submission to report, with its `queued` part; a
holder's pushes on `Peer push` rows, with each block's RDMA write; and a
reader's landings on `Peer landing` rows, phase by phase.

### Block verification (experimental)

`--speculative-rejection-sample-method block --enable-speculative-sampling --sampling-backend flashinfer`
verifies a sampled draft chain by block verification instead of token-wise
rejection. `--sampling-backend triton` (the ROCm path) runs it too. Because
block verification needs whole target rows, the Triton backend skips its
vocabulary-shard candidate selection and, unless the batch's top-k bounds the
candidates, sorts whole rows. The names follow vLLM: `--enable-speculative-sampling` is
`draft_sample_method=probabilistic`, and `--speculative-config` also accepts
the `draft_sample_method` and `rejection_sample_method` keys. It supports `DSPARK` (probabilistic Markov drafting) and `EAGLE3`
with `--speculative-eagle-topk 1`; block verification is defined on a single
chain, so draft trees are refused. EAGLE3 already samples its chain under
`--enable-speculative-sampling`, and its hot-token `q` is recorded over the full
vocabulary with zeros outside the draft vocabulary. The feature is disabled by
default; without it, the greedy DSpark path and the token-wise EAGLE3 verifier
are unchanged. The initial support scope is aggregate TP, including DCP, without
attention DP, DP sampling, pipeline parallelism or PD disaggregation. Other
combinations fail at startup.

Draft probabilities follow the request temperature; greedy requests retain
one-hot proposals. Target filtering and grammar masks still apply before
verification. The verifier uses clipped prefix likelihood ratios, selects the
longest accepted prefix, and samples a prefix-scaled positive residual (or a
target bonus token). It is not a single whole-block likelihood-ratio test.
The output uses the existing accepted-length and state rollback contract.

The existing per-request proposal RNG is reused. The accepted length depends
on every prefix coin, so no two verify steps of a request share a coin: the
FlashInfer backend draws fresh coins each step, and the Triton backend keys one step's
coins by the request's seed and the step's first verify position.
A stochastic output difference from greedy decoding is expected; validate the
output distribution and accuracy, rather than requiring identical token IDs.

Replacing `block` with `--synthetic-acceptance-length L` (the `synthetic`
method) gives a benchmark-only mode, the equivalent of vLLM's probabilistic
draft sampling with synthetic rejection; for `DSPARK` it also turns on sampled
Markov drafting. Unlike `block`, it needs `--sampling-backend flashinfer`.
The drafter still samples: the full-vocabulary draft logits (and DSpark's Markov
steps) and the recorded fp32 draft probabilities all stay on the path. Verify
gathers those probabilities and runs the standard draft-probability chain rule
for its cost; the synthetic length then replaces its outcome, as in the greedy
synthetic mode above. The block verifier itself is not run, because synthetic
rejection replaces it. The token at the cutoff is drawn from the target
probabilities at that position (the argmax for greedy requests); this costs one
full-vocabulary pass per request. Do not use generated text for correctness or
accuracy evaluation; validate the algorithm and its natural acceptance length
without this flag. Full-vocabulary draft gathering, probability storage, and
verification reductions all add work; measure their cost and natural acceptance
length before drawing performance conclusions.
