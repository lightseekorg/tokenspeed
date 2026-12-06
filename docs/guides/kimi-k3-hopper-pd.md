<a id="kimi-k3-on-hopper-with-pd-deepep-and-dspark"></a>
# Deploy Kimi K3 on Hopper with PD, DeepEP, and DSpark

Use this guide to configure and validate a Kimi K3 prefill/decode (PD)
deployment on Hopper. The layout uses 64 GPUs: four eight-GPU H200 nodes for
prefill (P) and four for decode (D). The runtime supports this configuration,
but you must complete the GPU validation procedures before treating a
deployment as validated.

The following table summarizes the prefill and decode engine configurations:

| Engine | Attention | Routed experts | Shared experts | Execution |
| --- | --- | --- | --- | --- |
| P | PP4, TP8, DP1 | EP8 within each stage, MoE TP1 | Stage TP8 | Eager, DeepEP normal |
| D | PP1, TP8, DP4 | EP32 across four nodes, MoE TP1 | Each replica's TP8 | Decode graph, DeepEP auto (low latency for decode) |

EP uses the same GPUs as attention. P and D both use attention TP8, so
CachePD does not change the target cache's TP shard width at handoff.

<a id="dependencies-and-model-contract"></a>
## Prerequisites

Prepare the following hardware, checkpoints, software, and deployment values
before you configure the engines.

### Hardware and checkpoints

- Provide four eight-GPU H200 nodes for P and four for D.
- Use the MXFP4 K3 target and a compatible `k3_dspark` checkpoint. Identify
  the target and draft checkpoint paths for the launcher.
- Use FlashMLA with BF16 target and draft caches for this Hopper example.
  Keep target cache precision identical on P and D.
- Configure checkpoint loading with `--load-format auto`.

Marlin executes packed W4A16 routed experts with BF16 activations. The
`tokenspeed_mla` implementation uses Blackwell instructions. Do not select it
on H100 or H200.

### Runtime and communication dependencies

- Build the kernel package with its Marlin CUDA extension on the GPU hosts.
- Install the matching FlashKDA package for `--kda-backend flashkda`. The
  FlashKDA backend selects the prefill scan, while KDA decode and verify use
  the platform-selected kernels.
- Build `tokenspeed-engine` from this checkout so its integrated scheduler
  includes the prefill role's decode-slot reserve and PD lifecycle counters.
  The standard dependency recipe below builds them together; no separate
  `tokenspeed-scheduler` installation is required.
- Use a DeepEP build that provides the legacy `Buffer` API with BF16
  low-latency support for the checkpoint's latent width and top-k. The
  standard K3 geometry is 3584 latent dimensions, top-k 16, and 896 experts:
  112 per P rank and 28 per D rank.
- For EP32 low latency, satisfy the installed DeepEP build's inter-node
  transport prerequisites. Use consistent dependency builds on all ranks.

DeepEP's normal interface returns local expert IDs, which feed Marlin's local
routing entry directly. The public global-ID entry translates IDs once before
using the same local computation. DeepEP low latency retains its compact,
device-counted schedule and shares the SiTU elementwise implementation with
the dense layout. K3 does not require an identity-expert `x_ori` argument on
low-latency combine.

### Deployment values

Collect the following values for your existing engine launcher:

- Target and draft checkpoint paths
- Node rank for each node
- Separate P and D rendezvous addresses
- Gateway transport
- Context length
- Memory utilization

<a id="engine-arguments"></a>
## Deploy the engines

Complete the following steps in order. The argument sets extend your existing
engine launcher; they are not complete launcher commands.

1. On each GPU host, install this checkout with the standard dependency
   recipe. For installation details, see
   [Getting started](getting-started.md).

   ```bash
   bash test/ci_system/install_deps.sh
   ```

   The recipe rebuilds the checkout's kernel and engine, including the
   integrated scheduler. It does not start the P, D, or SMG services.

2. In the existing engine launcher, add the following common arguments to both
   the P and D configurations. Replace `<K3_MODEL_PATH>` with the MXFP4 K3
   target path and `<K3_DSPARK_MODEL_PATH>` with the compatible DSpark draft
   checkpoint path.

   ```text
   --model <K3_MODEL_PATH>
   --speculative-draft-model-path <K3_DSPARK_MODEL_PATH>
   --speculative-algorithm DSPARK
   --speculative-num-draft-tokens 8
   --dtype bfloat16
   --kv-cache-dtype bfloat16
   --attention-backend flashmla
   --drafter-attention-backend flashmla
   --kda-backend flashkda
   --moe-backend marlin
   --all2all-backend deepep
   --world-size 32
   --nnodes 4
   --nprocs-per-node 8
   --attn-tp-size 8
   --dense-tp-size 8
   --moe-tp-size 1
   --disable-kvstore
   ```

   The verify width includes the anchor: eight target rows use seven DSpark
   proposal queries. Select a width that the draft checkpoint supports.

3. For each P node, combine the common arguments with the following
   role-specific arguments:

   ```text
   --disaggregation-mode prefill
   --pipeline-parallel-size 4
   --data-parallel-size 1
   --expert-parallel-size 8
   --deepep-mode normal
   --mm-encoder-tp-mode data
   --max-num-seqs 32
   --chunked-prefill-size 8192
   ```

   P runs eager in this configuration: the chunk pipeline
   (`--pipeline-parallel-size 4`) forces `--enforce-eager`, and DeepEP keeps
   the prefill graph off regardless. A prefill node without PP or DeepEP
   captures prefill CUDA graphs like any server. The runtime skips only the
   decode graph there because the role never decodes. The prefill node's layer
   windows partition the target decoder layers, excluding draft layers. The automatic
   split of 93 layers is `24,23,23,23`.

   `--pp-layer-partition 24,24,24,21` is another candidate: its first three
   boundaries align with the standard AttnRes blocks, and the last stage owns
   fewer target layers alongside context writing and draft execution. Measure
   stage time before choosing a partition for throughput.

4. For each D node, combine the common arguments with the following
   role-specific arguments:

   ```text
   --disaggregation-mode decode
   --pipeline-parallel-size 1
   --data-parallel-size 4
   --expert-parallel-size 32
   --deepep-mode auto
   --max-num-seqs 128
   --max-cudagraph-capture-size 32
   ```

   The `auto` mode keeps ordinary decode on low latency and CUDA graph. If
   cache pressure retracts a request, the scheduler images it to Host and
   restores it by a copy, never by a prefill, so the decode node runs no
   extend-shaped work. The image pool's default request capacity derives from
   `--max-num-seqs`. For pool sizing details and the effect of
   `--retraction-snapshot-ratio`, see
   [Retraction snapshot pool](../configuration/runtime.md#retraction-snapshot-pool).
   An explicit `0` removes the pool so that a capacity-blocked round aborts the
   newest resident with finish `err_type` 524 instead.

   The `--max-num-seqs` value is global across DP: this example allows 32
   requests per D replica and captures through that local batch size. Keep
   graph padding enabled, and omit `--enforce-eager`. An explicit capture-size
   list must also cover the intended workload. These settings do not establish
   a tested maximum context capacity or memory utilization.

5. Review the DeepEP low-latency send capacity for your workload before
   starting D. The capacity defaults to 256 token rows per rank, as for other
   models. Use `--low-latency-max-num-tokens-per-gpu` to set it explicitly.
   The runtime does not automatically derive or validate a workload bound at
   startup. It rejects nonpositive values and rejects a low-latency dispatch
   whose actual source batch exceeds the configured capacity.

   For token-sliced K3 in `auto` mode, size the capacity to cover at least:

   ```text
   ceil((max_num_seqs // attention_DP) * verify_width / attention_TP)
   ```

   The D example needs at least 32 source rows per EP rank but retains the
   default 256-row capacity unless you change it explicitly. To reduce that
   allocation for this configuration, pass
   `--low-latency-max-num-tokens-per-gpu 32`. Size for the full admissible
   batch, not just the CUDA graph ladder: larger eager batches remain
   possible. The selected value must also satisfy DeepEP's alignment
   requirements.

   The decode node runs no extend-shaped work: a retracted request is restored
   from its image, never re-prefilled. A pinned `low_latency` mode therefore
   needs only the decode batch's rows per rank. Prefer `auto` all the same
   because it keeps the default dispatch for anything that is not a
   graph-shaped decode step.

6. On each node, run one launcher with eight GPU workers. Supply the node rank,
   the role-specific rendezvous address, gateway transport, context length,
   and memory utilization that you collected. Use separate P and D rendezvous
   addresses. These argument sets do not configure or start an SMG gateway.

   Continue with the validation procedures before treating the deployment as
   validated.

<a id="token-layout-and-capacity"></a>
## Token routing and memory constraints

The runtime selects `KimiLinearMoEDeepEP` when it constructs each MoE. It owns
token slicing, projection placement, dispatch/combine, and the attention-TP
tail. Shared MLPs receive explicit TP rank, size, and group. They never infer
weight layout from a global all-to-all setting.

Each TP rank takes a disjoint slice of its attention batch before routing and
latent projection. DeepEP carries routed latent work and returns the combined
result to the source slice. A TP8 token gather restores that replica's latent
batch before normalization and the shared/up-projection TP reduction. No full
hidden-state or residual gather replicates the four attention-DP batches
across EP32.

DeepEP's own receive buffers still reserve expert capacity. The Marlin bridge
uses device counts to construct aligned work and bound intermediate storage by
source routes, avoiding SiTU work over the entire `experts * capacity` padding
extent. The common DeepEP MoE weight-processing path prepares communication
buffers before KV memory profiling. Measure persistent memory and
capture/runtime peaks separately.

Empty slices and idle DP ranks participate in both EP legs. The target's
persistent cache write slots identify graph padding on the GPU. Those routes
use an ID of `-1` and a weight of zero. The runtime does not use Python counts recorded
during capture as the live-token mask.

## Context production and handoff

A *tap* is one selected intermediate target hidden stream, with one vector per
token. The draft checkpoint specifies which layers and stream to read. For
example, `target_layer_ids=[2,23,47,71,89]` selects five taps. These zero-based
IDs refer to completed target layers. The number of taps is independent of the
draft network's depth and the four PP stages.

For `aux_hidden_stream=prefix`, each tap reads the prefix stream after its
named layer. For `attn_res`, it reads the result of the next consumer's
attention mixing. The final layer uses the output mixing. A tap's owner is the
stage with the weights needed to produce that stream.

K3 capture selection happens once after model loading through
`K3DSparkModel.configure_target`, on every stage. All block-draft models
implement the explicit `TargetCaptureConfigurator` setup interface. The
ordinary DSpark drafter binds execution resources without selecting taps
again. K3 capture and projection semantics stay in the model.

`DSparkContextProducer` coordinates DSpark context accumulation and cache
writes. The K3 draft model owns tap placement and projection arithmetic. PP
and non-PP use the same per-tap projection. P stages pass one FP32
`[tokens, draft_hidden]` accumulator alongside ordinary PP state. Per-tap
`fc_norm` precedes projection. `context_norm` follows the complete sum. The
model captures every AttnRes tap `L` at the entry to layer `L+1`, before that
layer's input normalization. The final tap uses the output mixer. The
checkpoint indices are unchanged, including when layer `L+1` begins another
pipeline stage.

Each stage loads the tap projection parameters it uses. Only the last P stage
also owns the complete DSpark proposal network and the draft cache. It writes
every draft layer's prompt context KV, samples the target's first output
token, and runs the ordinary drafter to generate real candidates for that
token. Proposal execution uses the target's output head.

The draft checkpoint must include `embed_tokens.weight` as a frozen copy of
the target embedding. The final P stage loads its TP shard because the target
embedding lives on the first stage. Non-PP execution on D continues to borrow
the target embedding. When sizing memory and choosing the PP partition,
include the final stage's proposal weights, embedding shard, activations, and
proposal execution time.

All P stages share one logical cache geometry, with target physical fields
assigned by stage and draft fields owned only by the last stage. The same
ownership drives producer readiness, sender filtering, and receiver routes. A
final producer barrier follows the completed drafter call, covering all draft
cache writes. Bootstrap publishes explicit field placement per stage. PD
routing does not reconstruct target/draft ownership. P and D must both use the
field-placement bootstrap contract from this revision.

P sends its sampled bootstrap token and the complete candidate window: the
anchor followed by DSpark proposals. D installs this window before its first
ordinary verify round, which can accept the supplied proposals and produce
the next candidate window through its local drafter. MLA, KDA recurrent/conv
state, and draft KV must all arrive before that round. The handoff uses the
existing candidate transfer and verify path.

<a id="mtp-nextn-on-the-prefill-pipeline"></a>
## Optional: Use MTP (NextN) on the prefill pipeline

`--speculative-algorithm MTP` with the K3 NextN checkpoint layer
(`model.layers.<num_hidden_layers>.*`, the default draft path) runs on the
same P pipeline. No stage produces anything across the pipeline: the NextN
layer reads the final hidden states the last stage already computes, so only
the last P stage holds the NextN layer, its embedding shard, and the draft
cache, samples the first token, runs the draft extend over the completed
prompt and the multi-step draft, and writes the candidate block. The other
stages build and load no draft model at all. The NextN checkpoint must ship
its `embed_tokens` weight: the last stage loads that TP shard because the
target embedding lives on the first stage, while the draft shares the
target's head as usual. Ownership, bootstrap placement, transfer routes, and
the candidate handoff are identical to the DSpark case, and layerwise transfer
(`--disaggregation-layerwise-interval`) works on every stage: only the last
stage finalizes a draft-final step. The last stage carries the NextN MoE layer
plus the draft extend and drafting time. Account for that layer and execution
time when sizing the last stage's memory and choosing `--pp-layer-partition`.
D keeps `--speculative-algorithm MTP` without PP and verifies the supplied
candidates as before.

<a id="validation"></a>
## Validate the deployment

Run the focused tests in the configured runtime environment, and then validate
the full serving topology on the GPU hosts. Keep runtime and kernel test roots
in separate `pytest` invocations to avoid their conflicting `conftest` module
names.

<a id="focused-test-commands"></a>
### Run focused tests

1. From the repository root, run the existing cache-transfer and model tests:

   ```bash
   PYTHONPATH=python:tokenspeed-kernel/python:test \
   python -m pytest -q \
     test/runtime/distributed/test_cache_pd_contract.py \
     test/runtime/test_cli_config_compat.py \
     test/runtime/test_kimi_k3_cache_spec.py \
     test/runtime/test_model_executor_cache_state.py
   ```

   Confirm that all tests pass.

2. In `tokenspeed-engine/`, test the engine's transfer planning between the
   two roles, including routes, block manifests, and copies:

   ```bash
   cargo test -p tokenspeed-pd
   ```

   Confirm that all tests pass.

3. From the repository root, run the existing K3 DSpark and capture tests:

   ```bash
   PYTHONPATH=python:tokenspeed-kernel/python:test \
   python -m pytest -q \
     test/runtime/test_kimi_k3_config.py \
     test/runtime/test_kimi_k3_eagle3.py \
     test/runtime/test_kimi_k3_dspark_model.py
   ```

   The configuration regressions check that the MTP layer passes a single MoE
   block through `create_kimi_linear_moe` and that DSpark rejects a tap count
   that disagrees with `num_target_layers`. The EAGLE3 capture test also checks
   completed-layer outputs with DFLASH capture disabled. Confirm that all
   tests pass.

4. From the repository root, run the existing one-node EP8 normal-dispatch
   smoke test:

   ```bash
   TEST_DEEPEP_MODE=normal \
   PYTHONPATH=python:tokenspeed-kernel/python:tokenspeed-kernel/test \
   torchrun --standalone --nproc-per-node=8 -m pytest -q \
     tokenspeed-kernel/test/nvidia/ops/moe/test_marlin_deepep_distributed.py
   ```

   Confirm that all tests pass.

5. In a separate process invocation, run the corresponding EP8 low-latency
   smoke test:

   ```bash
   TEST_DEEPEP_MODE=low_latency \
   PYTHONPATH=python:tokenspeed-kernel/python:tokenspeed-kernel/test \
   torchrun --standalone --nproc-per-node=8 -m pytest -q \
     tokenspeed-kernel/test/nvidia/ops/moe/test_marlin_deepep_distributed.py
   ```

   Confirm that all tests pass. Keep the normal and low-latency tests in
   separate process invocations because the DeepEP buffer is process-scoped.

These smoke tests use small expert matrices. Full K3 geometry, EP32 transport,
and graph replay require the full GPU validation.

### Validate the full serving topology

Complete the following validation steps on the GPU hosts:

1. Compare Marlin with the dequantized reference, and then test DeepEP normal
   EP8 and low-latency EP32 at actual K3 geometry. Include nonzero EP ranks,
   empty/unequal source batches, and skewed expert routing.
2. Compare eager and repeated graph MoE results while changing routes, active
   DP ranks, and live counts inside one capture bucket. Include batches below
   TP8 and padded verify rows.
3. Compare concatenated context projection with PP accumulation, including
   `fc_norm`, both configured tap streams, and PP boundaries. Floating-point
   addition order differs. Compare errors and finite values rather than
   requiring BF16 bitwise equality.
4. Validate P-to-D target/cache behavior without speculation, and then enable
   DSpark and compare initial logits, generation, and acceptance. Verify that
   P transfers its sampled anchor and actual proposals, and compare the first
   D verify round in eager mode and with graph replay.
5. Exercise chunked prompts, prefix hits, page boundaries, concurrency,
   cancellation, and repeated slot reuse. Keep graph enabled with unequal DP
   batches. `TOKENSPEED_GRAPH_DEBUG=1` checks metadata pointer stability during
   correctness runs.
6. Measure realistic prompts across concurrency levels. Record P computed
   input tokens/s, D output tokens/s, TTFT/TPOT, acceptance, per-rank memory
   peaks, and errors, with exact arguments and dependency versions.

Disabling the graph is a diagnostic comparison, not completion of the decode
graph requirement. This configuration alone does not demonstrate GPU
performance or stability.
