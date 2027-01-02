# Speculative decoding

Use this reference to configure draft models, draft trees, rejection sampling, and benchmark-only synthetic acceptance. The following table summarizes the command-line parameters and their requirements. For the experimental support scope, see [Block verification (experimental)](#block-verification-experimental).

| Parameter | Purpose |
| --- | --- |
| `--speculative-config` | JSON speculative decoding configuration. |
| `--speculative-algorithm` | Speculative algorithm, such as `EAGLE3`, `EAGLE4`, `MTP`, `DFLASH`, `DSPARK`, or `DUMMY`. `DUMMY` generates deterministic candidates without a draft checkpoint; it tests target multi-token verification, not draft-model quality. Set `--speculative-num-draft-tokens` above 1 and do not pass a draft model path. |
| `--enable-adaptive-verify` | Off by default. [Adaptive verification](../design/adaptive-verify.md) uses completed feedback and measured graph costs to choose how many target rows to verify. Requires chain decoding with graphs and no DP sampling. `DFLASH` supports `flashinfer`, `triton`, or `deepinfer` (dense proposals), with packed MHA limited to Hopper on CUDA. Adaptive DFlash is unavailable under `--numerics rl-bitwise`. Native DeepSeek V4.1 `DSPARK` accepts `deepinfer`, `greedy`, or `sonic` (`deepinfer` is the Ascend default and opt-in on NVIDIA/AMD). Set `--disable-prefill-graph` and use attention TP1 for sampled adaptive DSpark. |
| `--speculative-draft-model-path` | Draft model path or repo ID. |
| `--speculative-draft-model-revision` | Branch, tag, or commit of a draft in its own repo. Defaults to the repo's default branch. A draft inside the target checkpoint uses `--revision`. |
| `--speculative-draft-model-quantization` | Draft model quantization. Defaults to `unquant`. |
| `--speculative-draft-lm-head-quantization {none,fp8_weight_only}` | Qwen3.8, Qwen4 MoE and GLM-5.3-Flash MTP: `fp8_weight_only` makes a copy of the target's 16-bit LM head with E4M3 rows and one FP32 scale per vocabulary row at startup (allocated with the draft's weights, counted before the KV-cache budget; releasing `weights` releases it), and the draft steps project through it (`gemm.mv_fp8_weight`, half the bytes of the BF16 head); the target's verify keeps the BF16 head, so target outputs are unchanged. A draft numerics change: it can change acceptance, refused under `--numerics rl-bitwise` and `--model-update-config`. `none` (default) shares the target's head. |
| `--speculative-draft-moe-quantization {none,mxfp4}` | Qwen3.8 and Qwen4 MoE MTP: `mxfp4` quantizes the draft layer's BF16 routed experts to MXFP4 while they load, with the target's AMD Quark scheme (E8M0 scales from the group amax rounded to E2M1's mantissa, round-half-even codes; a serialized Quark expert re-quantizes to the same bits), so the draft runs the target's MXFP4 MoE kernels; the draft's other modules stay BF16. A draft numerics change, refused under `--numerics rl-bitwise`, `--model-update-config`, and `--decode-monokernel`. `none` (default) keeps them BF16. |
| `--speculative-num-steps` | Number of draft model steps. Defaults to `3`. |
| `--speculative-num-draft-tokens` | Number of draft tokens. Defaults to `--speculative-num-steps + 1`; required for draft trees. |
| `--synthetic-acceptance-length` | Benchmark-only mean emitted tokens per speculative verification, including the guaranteed target token. Unset disables it. |
| `--speculative-eagle-topk` | Children each draft node expands to per step. Defaults to `1` (a chain); above 1 the draft is a tree. |
| `--numerics` | With `DFLASH`, `rl-bitwise` automatically selects [batch-invariant draft attention and KV projection](../design/numerics.md#draft-forward-batch-invariance). The default `auto` keeps adaptive attention. Both modes use recorded proposals. |
| `--speculative-rejection-sample-method` | Verify rule, named as vLLM's `rejection_sample_method`: `standard` (default, token-wise), `block` (block verification; see [Block verification](#block-verification-experimental)), or `synthetic` (set by `--synthetic-acceptance-length`). |
| `--speculative-greedy-drafts` | MTP chains: propose each draft step's most likely token instead of a sample from the draft distribution. Supported with `flashinfer` (NVIDIA-only), `sonic` (NVIDIA-only), `triton`, or `greedy`; `deepinfer` rejects this option. On AMD, use `--sampling-backend triton` for sampled targets with greedy MTP drafts. The target still samples, so the output distribution is unchanged. Sampled requests usually accept fewer drafts, so it is off by default. |
| `--eagle3-layers-to-capture` | Target layers whose hidden states feed an `EAGLE3` or `EAGLE4` draft. A target whose forward returns no layer taps (for example Qwen3 or DeepSeek V4.1) refuses these drafts and `DFLASH` at startup. |
| `--speculative-exec-mode` | `EAGLE4` drafting (see [EAGLE-4](#eagle-4)): `-1` (default) static trees, `0` EAGLE-Harness dynamic chains and trees, `1` the same for evaluation runs, `2` measures the EAGLE-Harness cost data. |
| `--speculative-data-path` | EAGLE-Harness run directory: the cost data exec modes 0 and 1 read, which exec mode 2 writes. |
| `--speculative-compute-intensity` | EAGLE-Harness policy tier: `high_intensity` (default) or `low_intensity` for trees, `chain_intensity` for chains (`--speculative-eagle-topk 1`). |
| `--speculative-chain-width-table` | EAGLE-Harness chains in exec modes 0 and 1: `MIN_BS:WIDTH,...` fixes the verify width of rounds with at least `MIN_BS` live requests. `off` (default) lets the confidence rule decide every round. |
| `--disable-replay-ssm` | Stage every verify position's recurrent state instead of replaying the accepted tokens. ReplaySSM is on by default for supported Qwen GDN and Nemotron-H Mamba2 targets; `--enable-replay-ssm` is accepted as a deprecated no-op. |

Prefer `--speculative-config` for recipe-style launches because it keeps method,
draft model, and token count together.

## Draft graph overlap

Overlap requires the `greedy` backend, an MTP chain of at least two draft steps,
NVIDIA decode graphs, DP1/PP1 and a draft model that declares support
(currently the Qwen4-Exp MTP head). A zero-temperature request on a sampling
backend still uses that backend's proposal sampler. When overlap is enabled,
the decode graph releases the execution stream
after its first draft step, so the verified-state commit, output copies and the
next round's metadata refresh run beside the rest of the draft chain. Rank 0
logs whether it is on. `TOKENSPEED_DRAFT_GRAPH_OVERLAP=0` turns it off; `=1`
requires it and fails at startup when the configuration does not support it.
For more information, see [Whole-graph draft overlap](../design/unified_path.md#whole-graph-draft-overlap).

## Synthetic acceptance length

The `greedy`, `sonic`, and `flashinfer` (over sampled drafts) backends support
synthetic acceptance. Speculative decoding must be enabled, and
`--enable-output-logprobs` and draft trees are rejected at startup, as are the
other sampling backends. Prefill-only workers skip synthetic verification. A
sampled first window still needs its proposal rows. On the greedy backend, token
selection is always argmax, so stochastic sampling and penalties do not apply
there; use unconstrained greedy requests (`temperature: 0`) with it.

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

Either of the following argument forms configures three draft slots (verify
width four) and AL `2.6`:

```bash
--sampling-backend greedy --speculative-algorithm MTP --speculative-num-steps 3 --synthetic-acceptance-length 2.6
--sampling-backend greedy --speculative-config '{"method":"mtp","num_speculative_tokens":3,"synthetic_acceptance_length":2.6}'
```

Conflicting values between the flag and JSON configuration are rejected.
The value must be finite and speculative decoding must be enabled.
It selects the `synthetic` rejection method. On Sonic the cutoff token
comes from the target distribution at the forced position. Greedy rows take
the argmax, filtered rows draw from the selected candidates and unfiltered
rows draw from the full vocabulary.
For block drafters with implicit widths, the upper bound is checked against
the checkpoint's resolved verify width when the sampler is initialized.

## Draft chains and trees

`EAGLE3` and `MTP` drafts are chains by default: `--speculative-num-draft-tokens`
must equal `--speculative-num-steps + 1`. With `--speculative-eagle-topk` above 1
they draft a tree instead, and `--speculative-num-draft-tokens` is its node
budget (root included). Set it explicitly: topk 1..16, steps 1..10,
`(steps - 1) * topk` lane slots within the node budget, and at most 64 nodes. Trees need the `trtllm`
attention backends (`trtllm_mla` or `tokenspeed_mla` for MLA models) and the `flashinfer`, `greedy` or `triton` sampling backend; see
[draft-tree speculation](../design/tree-speculation.md) for the full scope.

### MTP head shapes

`MTP` serves two head shapes under one flag. An Eagle-like head (one MTP
layer chained on its own hidden, such as DeepSeek NextN) runs the Eagle chain.
A multi-depth head (one distinct depth layer per draft step over the same
window, such as Inkling, or an out-of-tree draft registered for the multi-depth
drafter) runs every depth from `0` through `--speculative-num-steps` minus 1
each round, so the draft checkpoint needs at least `--speculative-num-steps`
depths. Both shapes run under
attention data parallelism (idle ranks mirror the depth loop with empty
forwards) and with PD layerwise transfer
(`--disaggregation-layerwise-interval`), where the draft's per-depth cache
planes become ready together after the drafter runs. Multi-depth MTP uses
only locally available token and hidden-state pairs to update draft KV after
landing. The first proposals travel with their full distributions. Later
proposals can differ between fused and PD deployments.

## EAGLE-4

`EAGLE4` serves an EAGLE-4 draft, whose candidate head scores a short list of
candidate tokens per draft row instead of the whole vocabulary. Static mode (`--speculative-exec-mode -1`) supports trees. For a chain,
use EAGLE-Harness mode 0 or 1. The static chain head does not expose the
proposal logits needed to record its distribution.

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
same draft shape, TP size, attention backends, KV-cache dtype
(`--kv-cache-dtype`), and state dtype. Exec mode
`1` serves evaluation clients that write their batch size to
`<data path>/config/benchmark_config.json`: it runs like exec mode `0`,
except that a tree round far smaller than that batch drafts only the root's
children and verifies narrowly. Harness rounds, chains included,
run on the draft-tree path and share its requirements, with these limits:

- Trees: `--speculative-eagle-topk` 2, 4 or 8 with `high_intensity` or
  `low_intensity`, at most 256 requests per rank on AMD CDNA GPUs (32 on
  others), and within the serving modes' row limit below. The cost data
  should cover the served batch sizes
  (`measure_run --max-bs`): a larger batch uses the largest measured one's
  costs. Speculative serving runs batches above 80 eagerly unless
  `--max-cudagraph-capture-size` is raised; `measure_run` keeps the default,
  so its costs above 80 are eager ones.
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
- Serving modes 0 and 1 require `--sampling-backend flashinfer` or `triton`, with at most
  1024 `--max-num-seqs * --speculative-eagle-topk` rows (128 requests at top-k 8).
  The harness samples siblings without replacement from the parent's
  conditional distribution and records the probabilities for recursive tree
  rejection sampling. Mode 2 measures execution costs.

### Online verify width

`TOKENSPEED_EAGLE_HARNESS_W_POLICY=online` (off by default) caps each tree
round's verify width while serving, from the acceptance its rounds just
reached; the device policy still sizes each round within its cap, and a
batch's decode graph then forwards each request's first rows only, packed.
It needs the run directory's round costs, which `measure_run`'s round pass
measures on an exec-mode-0 engine of the served configuration (same capture
size, attention and sampling backends):

```bash
python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run \
    --model TARGET --draft-model DRAFT --run-dir RUN --tp-size 1 \
    --attention-backend mha --kv-cache-dtype auto \
    --compute-intensity high_intensity --topk 4 --num-steps 12 \
    --num-draft-tokens 16 --max-bs 256 --mamba-ssm-dtype float32 \
    --sampling-backend triton --max-cudagraph-capture-size 256 \
    --gpu-memory-utilization 0.85 --pass round
```

The round pass times every verify cap per decode graph batch size and
prompt length (`--round-contexts`) and fits `RUN/cost/round_costs.json`: a
round of verify width `w` drafting `D` depths at mean context `ctx` takes
`F_w(ctx) + D * dep(ctx)`. Measure it per (target, draft, GPU, draft shape,
compute intensity, capture size). Run the round pass two times at least,
at the same `--round-contexts`: each pass writes its own round samples, and
the fit reads every pass's, each batch size's fastest line per verify width
and depth (another job on the host makes a pass slow, never fast), with a
warning where a pass was more than 15% slower. The fit refuses a cost more
than 15% below the batch size before it (a cost does not fall with the
batch) and names the two batch sizes to measure again; where measuring them
again reads the same, a line reads fast: run the round pass two times in a
new run directory. After a code change that can alter the speed, use a new
run directory: the fit also reads the older build's samples.
`--round-batch-sizes` splits a run across GPUs: each part writes its round
samples only, and `--pass fit` then fits every part's into the file. Before
each decode graph's round the host picks the cap `C` maximizing

```text
rate(C) = AL(C) / (F(C, ctx) + D_C * dep(ctx))
```

where `AL(C)` is the accepted tokens per request of rounds at `C` (narrower
caps learn from the same verifies) and `F`, `D_C` the verify widths and
depths the device policy's rounds at `C` ran; the widest cap runs until 16
requests ran it, and `online_w.py` describes the estimates, probes and
hysteresis. Where the target's attention verifies a root alone
(`--attention-backend mha`), cap 0 is a candidate too: a W=0
round drafts nothing, and the next forward verifies each request's root
alone, `rate(0) = 1 / F_1(ctx)`. Round stats
(`TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=N`) add the running cap, `AL` per cap
and the switches. Where an attention backend of the target does not pack a
batch's verify (`packed_tree_verify_supported`; MHA and GDN do), the run
directory holds no round costs, or the rounds verify the full window only
(chains, rounds chained on the device, attention DP, vocabulary-sharded or
DP-sampled logits), the server warns and runs without caps.

## Draft-prob rejection sampling

A real chain records the distribution `q` used to draw each candidate `x`.
The standard verifier accepts when `u × q(x) < p(x)`, where `p` includes the
supported target filters, grammar and logit processors. At the first rejection
it draws from normalized `max(p − q, 0)`. After full acceptance it draws a
bonus from the final target row. The anchor has already been emitted. Accept
length includes the replacement or bonus, so accepting `m` candidates returns
`m + 1` tokens before stop conditions. A window of width one uses ordinary
target sampling.

For a dense draft head, `q = softmax(draft_logits / temperature)`. A greedy
request records a point mass. When both the target and the draft are point
masses, rejection sampling reduces to matching their deterministic picks.
The greedy backend uses this specialization after proposal validation.

For Eagle, MTP, DeepSeek V4.1 DSpark, and DFlash2 selector chains on the
`greedy` backend, each request slot stores one int32 token ID per proposal step.
This identifies the entire point mass and lets the draft head keep its fused
argmax where available. When Prefill sends proposals across PD, it still exports
full FP32 one-hot rows. Decode checks that each row has unit mass only at the
transmitted candidate before publishing its window. DFlash2 with
`--enable-adaptive-verify` keeps dense rows, because the verification budget
reads each proposal's probabilities. Greedy requests on a mixed sampling backend
retain that backend's q storage.

| Backend | Verification scope |
| --- | --- |
| `flashinfer` (default on NVIDIA) | Batch-stream chain, sparse-q, block, synthetic, packed adaptive DFlash, and recursive tree verification with temperature, top-k (< 128), top-p, grammar, and `--dp-sampling`. Silently ignores min-p, penalties, and logit bias. Not admitted by `--numerics rl-bitwise`. |
| `deepinfer` (default on Ascend) | Fixed-width dense chains with per-request streams, temperature, uncapped top-k, top-p, min-p, penalties, logit bias and grammar. Also supports packed adaptive DFlash (dense proposals), packed adaptive V4.1 DSpark, and `--numerics rl-bitwise`. Trees, sparse selector verification, and `--dp-sampling` are unsupported. |
| `greedy` | Point proposals and exact-match chain or tree verification. |
| `triton` | Dense chain rejection sampling, including top-p-only and mixed batches. Also supports sparse selector chains, recursive trees, adaptive DFlash and experimental block verification. No min-p, penalties or bias. |
| `sonic` | Chain rejection against the full target softmax for unfiltered requests. Filtered draws use the top 128 candidates. Recursive tree rejection is unsupported. |

Only sampled draft writers draw proposal noise. Deterministic point proposals
leave the target stream unchanged.

Sonic captures a separate decode graph for batches containing unfiltered
stochastic requests. It computes full target probabilities for the batch
and gathers sharded logits and proposal rows when needed. Greedy and filtered
requests in the same batch keep their fused results. Batches containing only
greedy or filtered requests skip the full-vocabulary calculation. With a
vocabulary-sharded head, Sonic warms the full-vocabulary gather at startup
even when CUDA graphs are disabled.

Each chain step records its sampled target-vocabulary ID alongside the
proposal distribution. After a remote prefill or snapshot restore, the
scheduler supplies an explicit anchor. Before verification, Decode checks
that anchor, the slot's readiness, the candidate IDs and their selected
probabilities in `(0, 1]`. Each vocabulary shard checks its own columns.
A failure on any rank terminates the affected request.

Ordinary local steps use the window and distribution the drafter published
together. Backends without local draft validation skip the separate handoff
check and its error reporting, so in a mixed batch only rows with explicit
anchors need that check. DeepInfer validates local drafts as well: a non-finite
draft row records zero probability mass and fails the affected request before
the next target verification rather than entering the integer draw. Context-only
prefill is an exception. Its first local draw can start without an explicit
anchor, so the executor checks those chains on every round.

### Migrating existing launches

| Old setting | Migration |
| --- | --- |
| `--enable-speculative-sampling` or `enable_speculative_sampling` | Remove it on every role. Select the algorithm, checkpoint and width as before. |
| `--enable-draft-forward-batch-invariant` or `enable_draft_forward_batch_invariant` | Remove it from CLI, YAML and Python settings. Use `--numerics rl-bitwise` on every DFLASH worker for batch-invariant drafting. |
| `draft_sample_method` in `--speculative-config` | Remove both `greedy` and `probabilistic` settings. For greedy drafts on MTP with sampled targets, use `--speculative-greedy-drafts` with `flashinfer` (NVIDIA-only), `sonic` (NVIDIA-only), or `triton` (on AMD, use `--sampling-backend triton`; `deepinfer` rejects this option, and `greedy` already uses argmax). Use request-level `temperature=0` or `top_k=1` for deterministic output. |
| `--spec-reject-draft-prob-threshold` or `spec_reject_draft_prob_threshold` | Remove it. The runtime owns the unwritten-row sentinel. |
| `rejection_sample_method` | Keep `standard` for token-wise verification. The experimental `block` rule and benchmark-only `synthetic` mode have separate requirements. |

Upgrade Prefill and Decode together and use the same numerical mode on both.
For `DFLASH`, `rl-bitwise` requires an unquantized GQA draft with sliding
windows in every layer, a compatible `mha` or `triton` drafter backend and a
batch-invariant BF16 GEMM provider. Unsupported combinations fail at startup.
If a previous `rl-bitwise` deployment used adaptive DFlash attention, recheck
fixed-seed outputs after upgrading. Other draft algorithms keep their own
numerical requirements.

For rank-local resident capacity `C`, the dense proposal pool occupies
`(C + 2) × num_draft_tokens × V × 4` bytes. `V` counts output columns stored
on the rank. Prefill exports the full vocabulary. A sharded Decode worker
can keep its own columns where the selected sampler supports sharded verification.
DeepInfer consumes complete vocabulary rows.

### DFLASH with a base draft

The base draft computes the whole block in one forward. Its rows are
conditionally independent given the committed context. A single projection
produces all draft logits, and each step uses its own noise offset. The
verifier reads the recorded dense distribution for every position.

- The persistent proposal pool has the same layout as for step drafters.
  The block projection also materializes logits for all proposal positions.
  For a 16-bit head these take `(num_draft_tokens - 1) × batch × vocab_size × 2`
  bytes during drafting.
- Base DFlash uses the target's LM head. When `--lm-head-tp-size` spans
  attention DP ranks, the ranks exchange proposal rows and return full
  vocabulary logits to the request owners. Idle ranks participate in the
  exchange whenever another rank in the group has rows.

### DeepSeek V4.1 DSpark with a sharded LM head

For small decode batches on GB200 or GB300, try `--lm-head-tp-size 4` with
attention DP and TP1 for attention and dense layers. The size sets how many
consecutive ranks share one LM head. Decode can overlap projection with
communication within a host or across hosts with NVLink fabric memory
available on every rank in the group. The default replicated head can be
faster at high concurrency because it avoids exchanging logits.

A BF16 draft head sharded across DP ranks always emits BF16 base logits. A
non-DP-sharded BF16 head (`local_base_logits`) emits BF16 base logits on CUDA
for Sonic or greedy outside the bitwise envelopes. It keeps FP32 base logits
for DeepInfer, under `rl-bitwise`, on CDNA5, on Ascend, and on CPU. With
`--decode-monokernel` on AMD, steps of up to 32 draft rows emit FP32 base
logits. BF16 base logits can affect acceptance length. On the in-place sampled
path, Markov-corrected logits also stay in BF16 while recorded proposal
probabilities remain FP32.

### Dense proposals across PD

Match the model, draft, output vocabulary, numerical mode, sampling parameters
and backend on both roles. Dense chains include base DFlash, Eagle, multi-depth MTP and
Markov DSpark. DFlash2 expands its sparse representation at the wire boundary.
DeepSeek V4.1 DSpark sends its first block with the final prompt chunk.
Decode verifies it immediately using the transferred SWA context and
proposal distributions. Trees require topology and remain outside this protocol.

Prefill samples one target token, the anchor. Each autoregressive draft step
feeds its sampled token into the next step. The final prompt chunk sends the
anchor and candidate IDs together with the complete FP32 distribution `q`
used for each draw. With `S = speculative_num_draft_tokens - 1` proposals and
output vocabulary size `V`, the tagged probability payload is `1 + 4 × S × V`
bytes, excluding IDs. Both roles check the 64 MiB control message limit at
startup, including candidate IDs, status fields and optional scores. Reduce
`--speculative-num-draft-tokens` if the complete message would exceed it.
Decode installs its columns of each row before publishing
the window. The anchor is already accepted. Multi-depth MTP has a separate
[cross-round state limitation](../design/unified_path.md#pd-decode-nodes).

If the first target token finishes the request, Decode needs no proposals.
Otherwise, Decode checks the anchor, candidate count and range, payload
format and size, and that each proposed token has probability in `(0, 1]`.
A missing or invalid proposal on any rank aborts that request across the
replica. Deploy matching versions on both roles. Hidden-state payloads
are unsupported.

### DFLASH with a DFlash2 draft

DFlash2 and DFlash2 Domino use the `DFLASH` algorithm name. Both support
recorded proposals under `auto`. Model construction rejects them under
`rl-bitwise` because their decoder layers do not meet the
[batch-invariant draft contract](../design/numerics.md#draft-forward-batch-invariance).

Each step samples one of the selector's distinct `K` global token IDs.
The distribution is the softmax of the outgoing edge scores at the request's
temperature, conditional on the previous pick. A greedy row records one-hot
mass. A top-p-only request still samples the proposal.

For the DFlash2 selector with standard rejection, `flashinfer` and `triton` store `K` FP32
probabilities and `K` token IDs per step in `RuntimeStates.future_draft_q`.
Dense verifiers, including DeepInfer and Sonic, and Triton block verification
use the shared proposal sampler with scores of negative infinity outside the
candidate set. Adaptive Triton verification reads the sparse selector records;
adaptive FlashInfer uses dense rows.
The `greedy` backend walks the best edges and stores token IDs only; an exact
score tie goes to the lowest token ID. Across PD, omitted vocabulary columns
are zero. Decode reconstructs all nonzero entries or invalidates a row whose
support exceeds the selector width.

Triton block rejection uses dense proposals on Prefill, Decode and fused
workers, even though Prefill only needs a single target sampling row.
Proposal draws use the logical token
position, so changing the final prompt chunk's starting offset preserves the
random key.

## Block drafters

Base DFlash, static Markov DSpark, Inkling2 and DFlash2 Domino use the
shared proposal sampler for both greedy and stochastic requests. A greedy
draw records unit mass at the selected token. Each drafter requires a bound
sampler before it can write a candidate block. On the `greedy` backend, static
Markov DSpark proposes point IDs instead, the tiled sampler's greedy draw
outside the bitwise envelopes. When equal, unpadded tensor-parallel shards
tile the vocabulary, each Markov step runs on the rank's own shard and
exchanges one best key per row, not the logits. The sparse DFlash2 selector
records its own conditional probabilities and token IDs.

The tiled sampler can skip the step lookup when vocabulary columns are
contiguous and row strides are multiples of eight elements. For example,
one DSpark step reads logits with a row stride of `steps * vocab` and bias
with a stride of `vocab`. Only the probability writeback uses the alignment
to vectorize loads. The proposal reduction preserves its FP32 summation
order and the mapping between tokens and random draws.

`DFLASH` and `DSPARK` are block drafters: one draft forward proposes a whole
block instead of one token per step, so their two token counts are coupled.
`--speculative-num-draft-tokens` is the verify width -- one anchor row plus one
row per drafted token -- and `--speculative-num-steps` must be one less. Left
at their defaults, both come from the draft checkpoint's `block_size`. An
explicit launch may draft fewer tokens than the checkpoint block size,
including on DeepSeek V4.1 DSpark. Only `DFLASH` may draft more. The two
families use different conventions for the default widths.

- DSpark checkpoints store the drafted token count, so `block_size`
  (`dspark_block_size` on same-checkpoint DSpark) equals
  `--speculative-num-steps`. `block_size: 8` wants `--speculative-num-steps 8
  --speculative-num-draft-tokens 9`.
- DFlash and DFlash2 checkpoints store the verify width, so `block_size` equals
  `--speculative-num-steps + 1`. `block_size: 8` wants
  `--speculative-num-steps 7 --speculative-num-draft-tokens 8`.

A checkpoint that declares no `block_size` leaves both flags as given.

For a native `DSparkDraftModel`, set `is_causal` or `dflash_config.causal`
to `true` to mask later proposal rows, or `false` for bidirectional block
attention. `is_causal` takes precedence. TokenSpeed supplies the published
Ergo draft's causal declaration when it loads the matching target and draft together.
Legacy DSpark exports without these fields retain bidirectional blocks.

### DFlash2 architectures

A checkpoint whose architecture is `DFlash2DraftModel` uses the same `DFLASH`
launch method. TokenSpeed selects its grouped-convolution and candidate-selector
runtime from the checkpoint architecture, so you need no separate algorithm
flag. See [selector sampling](#dflash-with-a-dflash2-draft).
`DFlash2BeamDraftModel`, Beam's drafter, is a DFlash2 drafter as well.
`DFlash2DominoDraftModel`, the v2 drafts' Domino corrector, is one too: a small
transformer replaces the candidate selector and picks the block's tokens one
at a time from a shared candidate pool. Domino records a dense `q` with zero
mass outside the pool. For greedy requests the row is one-hot at the best
corrected candidate.

### Pipeline-parallel prefill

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

### Draft attention backends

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

## Block verification (experimental)

`--speculative-rejection-sample-method block` with `--sampling-backend flashinfer`
or `--sampling-backend triton` verifies a sampled draft chain by block
verification instead of token-wise rejection. Because it needs whole target
rows, Triton skips vocabulary-shard candidate selection and, unless top-k
bounds the candidates, sorts whole rows. The JSON key is
`rejection_sample_method`.

Block verification supports `DSPARK`, `EAGLE3` with
`--speculative-eagle-topk 1`, and `DFLASH` chains. Eagle records its
hot-token distribution over the full vocabulary with zeros outside the draft
vocabulary. DFlash, DFlash2 and Domino record dense whole-vocabulary proposal
rows (FlashInfer also reads sparse selector rows up to width 32). Attention DP
and PD decode are supported; DP sampling and pipeline parallelism are
unsupported. Prefill-only workers perform no verification.
See [Dense proposals across PD](#dense-proposals-across-pd) for handoff storage.

Sampled drafts follow the request temperature. Greedy drafts record one-hot
proposals. Target filtering and grammar masks still apply before
verification. The verifier uses clipped prefix likelihood ratios, selects the
longest accepted prefix, and samples a prefix-scaled positive residual (or a
target bonus token). It is not a single whole-block likelihood-ratio test.
The output uses the existing accepted-length and state rollback contract.

The existing per-request proposal RNG is reused. The accepted length depends on
every prefix coin, so no two verify steps of a request share a coin: FlashInfer
draws fresh coins each step from per-slot CPU generators, and Triton keys one
step's coins by the request's seed and first verify position. A stochastic
output difference from greedy decoding is expected; validate the output
distribution and accuracy, rather than requiring identical token IDs.

On FlashInfer, `--synthetic-acceptance-length L` runs the standard chain
verifier for its cost and then replaces the result with a forced length. The
token at the cutoff is drawn from the target probabilities at that position
(the argmax for greedy requests). Do not use generated text for correctness or
accuracy evaluation; validate the algorithm and its natural acceptance length
without this flag. Full-vocabulary draft gathering, probability storage and
verification reductions add work; measure their cost and natural acceptance
length before drawing performance conclusions.
